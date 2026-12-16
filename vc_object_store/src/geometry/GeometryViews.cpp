#include "vc_object_store/store/GeometryViews.hpp"
#include "vc_object_store/objects/StoreReader.hpp"
#include "vc_object_store/geometry/ArrayBytes.hpp"
#include "geometry/ArrayLayout.hpp"
#include "geometry/GeometryToken.hpp"
#include "internal/Database.hpp"
#include "vc_object_store/Uuid.hpp"
#include <map>
#include <nlohmann/json.hpp>
#include <cmath>
#include <limits>

namespace vc::objects {
namespace detail {
struct GeometryReadState {
    std::shared_ptr<ObjectStore> lease;
    // The snapshot's own transaction and reader, or none when it borrows the
    // caller's transaction or reader.
    std::unique_ptr<ReadTxn> owned;
    std::unique_ptr<LocalStoreReader> local;
    const StoreReader* reader = nullptr;
    explicit GeometryReadState(ObjectStore& store)
        : owned(std::make_unique<ReadTxn>(store.read())),
          local(std::make_unique<LocalStoreReader>(store, *owned)), reader(local.get()) {}
    GeometryReadState(const ObjectStore& store, const Txn& borrowed)
        : local(std::make_unique<LocalStoreReader>(store, borrowed)), reader(local.get()) {}
    explicit GeometryReadState(const StoreReader& borrowed) : reader(&borrowed) {}
    void require() const {
        if (!reader || !reader->active()) throw std::runtime_error("geometry snapshot is closed");
    }
};
struct GeometryViewState {
    std::shared_ptr<GeometryReadState> read;
    GeometryRevision revision;
    std::optional<ObjectRevision> object;
    std::optional<std::map<int64_t, int64_t>> pointIndex;
    void requireCurrent() const {
        read->require();
        const auto* local = dynamic_cast<const LocalStoreReader*>(read->reader);
        if (!local || sqlite3_txn_state(ObjectStoreImplAccess::conn(local->txn()), "main") != SQLITE_TXN_WRITE) return;
        const auto current = local->geometryRevision(revision.uuid);
        if(!current||current->contentHash!=revision.contentHash)
            throw std::runtime_error("current geometry view changed; reload the view");
    }
    const GeometryArrayInfo& array(const std::string& name) const {
        requireCurrent();
        const auto it = std::find_if(revision.arrays.begin(), revision.arrays.end(),
            [&](const auto& a) { return a.name == name; });
        if (it == revision.arrays.end()) throw std::invalid_argument("missing geometry array: " + name);
        return *it;
    }
    void require(const char* name, const char* dtype, size_t rank) const {
        requireArrayLayout(array(name), dtype, rank);
    }
    std::vector<uint8_t> range(const std::string& name, int64_t start, int64_t count) const {
        const auto& a = array(name);
        const auto size = a.shape[0];
        if (start < 0 || count < 0 || start > size || count > size - start)
            throw std::out_of_range("geometry point range out of bounds");
        const int64_t stride = (a.dtype == "<f8" || a.dtype == "<i8" ? 8 : 4) * (a.shape.size() > 1 ? 3 : 1);
        return read->reader->readGeometryArray(revision.uuid, name, start * stride, count * stride);
    }
    std::optional<int64_t> indexOf(int64_t id) {
        requireCurrent();
        if (id < 0) return std::nullopt;
        if (!pointIndex) {
            const auto bytes = range("point_ids", 0, array("point_ids").shape[0]);
            std::vector<int64_t> ids(bytes.size() / 8);
            copyScalars<int64_t>(bytes, ids);
            std::map<int64_t, int64_t> index;
            for (size_t i = 0; i < ids.size(); ++i)
                if (ids[i] < 0 || !index.emplace(ids[i], int64_t(i)).second)
                    throw std::invalid_argument("point IDs must be nonnegative and unique");
            pointIndex = std::move(index);
        }
        const auto it = pointIndex->find(id);
        return it == pointIndex->end() ? std::nullopt : std::optional<int64_t>(it->second);
    }
};
}
namespace {
using State = detail::GeometryViewState;
template<class T> std::vector<std::array<T, 3>> points(const State& state, const char* name, int64_t start, int64_t count)
{
    auto result = detail::xyzValues<T>(state.range(name, start, count));
    if constexpr (std::is_floating_point_v<T>)
        for (const auto& p : result) for (auto v : p)
            if (!std::isfinite(v)) throw std::invalid_argument("geometry requires finite coordinates");
    return result;
}
}

GeometrySnapshot::GeometrySnapshot(ObjectStore& db) : state_(std::make_shared<detail::GeometryReadState>(db)) {}
GeometrySnapshot::GeometrySnapshot(std::shared_ptr<ObjectStore> db)
{
    if (!db) throw std::invalid_argument("geometry snapshot requires a store");
    state_ = std::make_shared<detail::GeometryReadState>(*db);
    state_->lease = std::move(db);
}
GeometrySnapshot::GeometrySnapshot(const ObjectStore& db, const Txn& txn)
    : state_(std::make_shared<detail::GeometryReadState>(db, txn)) {}
GeometrySnapshot::GeometrySnapshot(const StoreReader& reader)
    : state_(std::make_shared<detail::GeometryReadState>(reader)) {}
TransformedGeometryView GeometrySnapshot::viewTransformedAt(const std::string& uuid,const std::string& target,
    double targetScale,const VolumeTransforms* context) const
{
    return std::visit([&](const auto& view) { return view.viewTransformedAt(target, targetScale, context); }, geometry(uuid));
}
TransformedGeometryView GeometrySnapshot::viewTransformedAt(const ObjectRevision& object,const std::string& target,
    double targetScale,const VolumeTransforms* context) const
{
    return std::visit([&](const auto& view) { return view.viewTransformedAt(target, targetScale, context); }, geometry(object));
}

TransformedGeometryView GeometrySnapshot::viewStored(const std::string& uuid,
    const std::optional<std::string>& geometryRevision) const
{
    return TransformedGeometryView(geometry(uuid,geometryRevision),VolumeAffine::identity(),std::string{},1);
}

TransformedGeometryView GeometryView::viewTransformedAt(const std::string& target,double scale,const VolumeTransforms* context) const {
    state_->read->require();
    const auto& reader=*state_->read->reader;
    const auto record=state_->object ? state_->object : reader.objectAtGeometry(state_->revision.uuid);
    if(!record)throw std::invalid_argument("geometry revision has no recorded coordinate metadata");
    if(record->objectUuid!=state_->revision.objectUuid||record->geometryRevision!=state_->revision.uuid||!record->metadataComplete)
        throw std::invalid_argument("object revision does not name this geometry and its coordinate metadata");
    const auto local=context?VolumeTransforms{}:reader.volumeTransforms();
    const auto mapping=(context?*context:local).toVolume(nlohmann::json::parse(record->record.meta),target,scale);
    if(!mapping)throw MappingUnavailable("object has no unambiguous transform to volume "+target);
    return TransformedGeometryView(GeometrySnapshot(state_->read).typed(state_),*mapping,target,scale);
}

std::vector<vcr::catalog::TransformResolution> GeometryView::availableTransforms() const {
    state_->read->require();
    const auto record=state_->object ? state_->object : state_->read->reader->objectAtGeometry(state_->revision.uuid);
    if(!record)throw std::invalid_argument("geometry revision has no recorded coordinate metadata");
    return state_->read->reader->availableTransforms(*record);
}

void GeometrySnapshot::close()
{
    state_->reader = nullptr;
    state_->local.reset();
    state_->owned.reset();
    state_->lease.reset();
}
bool GeometrySnapshot::active() const { return state_->reader && state_->reader->active(); }
std::shared_ptr<State> GeometrySnapshot::view(const std::string& id, const std::string& kind,
                                              const std::optional<std::string>& geometryRevision) const
{
    state_->require();
    if (geometryRevision) return payload(id, kind, *geometryRevision);
    const auto object = state_->reader->currentObject(id);
    if (!object) throw std::invalid_argument("object not found");
    return view(*object, kind);
}
std::shared_ptr<State> GeometrySnapshot::payload(const std::string& id, const std::string& kind,
                                               const std::string& geometry) const
{
    state_->require();
    const auto revision = state_->reader->geometryRevision(geometry);
    if (!revision) throw std::invalid_argument("object has no stored geometry");
    if (revision->objectUuid != util::canonicalUuid(id))
        throw std::invalid_argument("geometry revision belongs to another object");
    if (!kind.empty() && revision->kind != kind) throw std::invalid_argument("geometry kind mismatch: expected " + kind);
    if (revision->formatVersion != 1 || revision->coordinateSystem != "source_xyz")
        throw std::invalid_argument("unsupported geometry version or coordinate system");
    auto result = std::make_shared<State>();
    result->read = state_; result->revision = *revision;
    if (revision->kind == "point_collection") {
        result->require("points", "<f8", 2);
        result->require("point_ids", "<i8", 1);
        if (result->array("points").shape[0] != result->array("point_ids").shape[0])
            throw std::invalid_argument("point IDs and coordinates differ in length");
    } else if (revision->kind == "fiber") {
        result->require("control_points", "<f8", 2);
        result->require("line_points", "<f8", 2);
    } else if (revision->kind == "track") result->require("points", "<i4", 2);
    else if (revision->kind == "umbilicus") result->require("points", "<f8", 2);
    else if (revision->kind == "surface") result->require("points", "<f4", 3);
    else throw std::invalid_argument("unsupported geometry kind");
    return result;
}
PointCollectionView GeometrySnapshot::pointCollection(const std::string& id, const std::optional<std::string>& revision) const { return PointCollectionView(view(id, "point_collection", revision)); }
FiberView GeometrySnapshot::fiber(const std::string& id, const std::optional<std::string>& revision) const { return FiberView(view(id, "fiber", revision)); }
TrackView GeometrySnapshot::track(const std::string& id, const std::optional<std::string>& revision) const { return TrackView(view(id, "track", revision)); }
UmbilicusView GeometrySnapshot::umbilicus(const std::string& id, const std::optional<std::string>& revision) const { return UmbilicusView(view(id, "umbilicus", revision)); }
SurfaceView GeometrySnapshot::surface(const std::string& id, const std::optional<std::string>& revision) const { return SurfaceView(view(id, "surface", revision)); }
TypedGeometryView GeometrySnapshot::geometry(const std::string& id, const std::optional<std::string>& revision) const
{
    return typed(view(id, "", revision));
}
ObjectRevision GeometrySnapshot::selected(const ObjectVersion& reference) const
{
    state_->require();
    const auto selected = state_->reader->selectedObject(reference.objectUuid, {}, {}, reference);
    if (!selected) throw std::invalid_argument("selected object is not retained");
    return *selected;
}
std::shared_ptr<State> GeometrySnapshot::view(const ObjectRevision& object, const std::string& kind) const
{
    if (object.deleted || !object.metadataComplete || !object.geometryRevision)
        throw std::invalid_argument("selected object has no geometry or coordinate metadata");
    auto result = payload(object.objectUuid, kind, *object.geometryRevision);
    result->object = object;
    return result;
}
PointCollectionView GeometrySnapshot::pointCollection(const ObjectRevision& object) const { return PointCollectionView(view(object, "point_collection")); }
FiberView GeometrySnapshot::fiber(const ObjectRevision& object) const { return FiberView(view(object, "fiber")); }
TrackView GeometrySnapshot::track(const ObjectRevision& object) const { return TrackView(view(object, "track")); }
UmbilicusView GeometrySnapshot::umbilicus(const ObjectRevision& object) const { return UmbilicusView(view(object, "umbilicus")); }
SurfaceView GeometrySnapshot::surface(const ObjectRevision& object) const { return SurfaceView(view(object, "surface")); }
TypedGeometryView GeometrySnapshot::geometry(const ObjectRevision& object) const { return typed(view(object, "")); }
TypedGeometryView GeometrySnapshot::typed(std::shared_ptr<State> s) const
{
    if (s->revision.kind == "point_collection") return PointCollectionView(s);
    if (s->revision.kind == "fiber") return FiberView(s);
    if (s->revision.kind == "track") return TrackView(s);
    if (s->revision.kind == "umbilicus") return UmbilicusView(s);
    return SurfaceView(s);
}

GeometryView::GeometryView(std::shared_ptr<State> state) : state_(std::move(state)) {}
const GeometryRevision& GeometryView::revision() const { state_->requireCurrent(); return state_->revision; }
std::optional<int64_t> GeometryView::version() const { const auto ref = reference(); return ref ? std::optional(ref->version) : std::nullopt; }
std::optional<ObjectVersion> GeometryView::reference() const { state_->read->require(); return state_->object ? std::optional(state_->object->reference()) : std::nullopt; }
geometry::Geometry GeometryView::loadGeometry() const
{
    state_->requireCurrent();
    GeometryData data;
    data.kind = state_->revision.kind;
    data.formatVersion = state_->revision.formatVersion;
    data.coordinateSystem = state_->revision.coordinateSystem;
    data.attributes = state_->revision.attributes;
    for (const auto& a : state_->revision.arrays)
        data.arrays.push_back({a.name, a.dtype, a.shape,
            state_->read->reader->readGeometryArray(state_->revision.uuid, a.name)});
    return geometry::decode(data);
}
int64_t PointCollectionView::size() const { return state_->array("points").shape[0]; }
std::vector<geometry::PointId> PointCollectionView::ids(int64_t start, int64_t count) const
{
    const auto bytes = state_->range("point_ids", start, count);
    std::vector<int64_t> result(bytes.size() / 8);
    detail::copyScalars<int64_t>(bytes, result);
    return result;
}
std::vector<geometry::Point> PointCollectionView::points(int64_t start, int64_t count) const { return objects::points<double>(*state_, "points", start, count); }
std::optional<geometry::Point> PointCollectionView::point(int64_t id) const
{
    const auto index = state_->indexOf(id);
    return index ? std::optional<geometry::Point>(points(*index, 1).front()) : std::nullopt;
}
geometry::PointCollection PointCollectionView::load() const { return std::get<geometry::PointCollection>(loadGeometry()); }
int64_t FiberView::controlPointCount() const { return state_->array("control_points").shape[0]; }
int64_t FiberView::linePointCount() const { return state_->array("line_points").shape[0]; }
std::vector<geometry::Point> FiberView::controlPoints(int64_t start, int64_t count) const { return objects::points<double>(*state_, "control_points", start, count); }
std::vector<geometry::PointId> FiberView::controlPointIds(int64_t start, int64_t count) const
{
    return scalarsFromBytes<int64_t>(state_->range("control_point_ids", start, count));
}
std::vector<geometry::Point> FiberView::linePoints(int64_t start, int64_t count) const { return objects::points<double>(*state_, "line_points", start, count); }
geometry::Fiber FiberView::load() const { return std::get<geometry::Fiber>(loadGeometry()); }
int64_t TrackView::size() const { return state_->array("points").shape[0]; }
std::vector<geometry::TrackPoint> TrackView::points(int64_t start, int64_t count) const { return objects::points<int32_t>(*state_, "points", start, count); }
geometry::Track TrackView::load() const { return std::get<geometry::Track>(loadGeometry()); }
int64_t UmbilicusView::size() const { return state_->array("points").shape[0]; }
std::vector<geometry::Point> UmbilicusView::points(int64_t start, int64_t count) const { return objects::points<double>(*state_, "points", start, count); }
geometry::Umbilicus UmbilicusView::load() const { return std::get<geometry::Umbilicus>(loadGeometry()); }
int64_t SurfaceView::rows() const { return state_->array("points").shape[0]; }
int64_t SurfaceView::columns() const { return state_->array("points").shape[1]; }
std::array<double, 2> SurfaceView::scale() const
{
    state_->requireCurrent();
    auto value = nlohmann::json::parse(state_->revision.attributes).at("scale").get<std::array<double, 2>>();
    for (auto v : value) if (!(v > 0) || !std::isfinite(v)) throw std::invalid_argument("invalid surface scale");
    return value;
}
geometry::SurfacePoint SurfaceView::vertex(int64_t row, int64_t column) const { return readTile(row, column, 1, 1).points.front(); }
bool SurfaceView::valid(int64_t row, int64_t column) const { return readTile(row, column, 1, 1).valid(0, 0); }
geometry::Surface SurfaceView::readTile(int64_t row, int64_t column, int64_t rows, int64_t columns) const
{
    state_->requireCurrent();
    const auto bytes = state_->read->reader->readGeometryRectangle(
        state_->revision.uuid, "points", row, column, rows, columns);
    geometry::Surface result{rows, columns, scale(), detail::xyzValues<float>(bytes)};
    // Vertices without coordinates read as the sentinel; exact stored bits stay
    // available through readGeometryRectangle.
    for (auto& p : result.points)
        if (!geometry::validSurfacePoint(p)) p = {-1, -1, -1};
    const auto& arrays = state_->revision.arrays;
    if (std::any_of(arrays.begin(), arrays.end(), [](const auto& a) { return a.name == detail::surfaceValidChannel; }))
        result.validity = state_->read->reader->readGeometryRectangle(
            state_->revision.uuid, detail::surfaceValidChannel, row, column, rows, columns);
    result.validate();
    return result;
}
geometry::Surface SurfaceView::load() const { return std::get<geometry::Surface>(loadGeometry()); }


const GeometryRevision& TransformedGeometryView::revision() const {
    return std::visit([](const auto& v)->const GeometryRevision&{return v.revision();},source_);
}
std::optional<int64_t> TransformedGeometryView::version() const {
    return std::visit([](const auto& v){return v.version();},source_);
}
std::vector<geometry::Point> TransformedGeometryView::points(const std::string& array,int64_t start,int64_t count) const {
    auto result=std::visit([&](const auto& v)->std::vector<geometry::Point>{
        using T=std::decay_t<decltype(v)>;
        if constexpr(std::is_same_v<T,FiberView>) {
            if(array=="control_points")return v.controlPoints(start,count);
            if(array=="line_points")return v.linePoints(start,count);
        } else if constexpr(std::is_same_v<T,SurfaceView>) {
            throw std::invalid_argument("use readTile for a surface");
        } else if constexpr(std::is_same_v<T,TrackView>) {
            if(array=="points") {
                auto stored=v.points(start,count);std::vector<geometry::Point> out;out.reserve(stored.size());
                for(const auto& p:stored)out.push_back({double(p[0]),double(p[1]),double(p[2])});return out;
            }
        } else {if(array=="points")return v.points(start,count);}
        throw std::invalid_argument("not a coordinate array: "+array);
    },source_);
    for(auto& p:result)p=mapping_.apply(p);
    return result;
}
TransformedSurfaceTile TransformedGeometryView::readTile(int64_t row, int64_t column, int64_t rows, int64_t columns,
                                                          bool applyValidity) const {
    const auto* surface=std::get_if<SurfaceView>(&source_);
    if(!surface)throw std::invalid_argument("not a surface");
    const auto source=surface->readTile(row,column,rows,columns);
    TransformedSurfaceTile result{rows,columns};
    result.scale=source.scale;
    // A general affine has no single voxel step. Isotropic mappings do, and
    // preserve the existing grid-step convention of a uniformly scaled surface.
    if(const auto similarity=mapping_.similarityScale())
        for(auto& step:result.scale)step/=*similarity;
    result.points.reserve(source.points.size());result.validity.reserve(source.points.size());
    if (!applyValidity) result.coordinatePresence.reserve(source.points.size());
    for(size_t i=0;i<source.points.size();++i) {
        const auto& p=source.points[i];
        const bool present = geometry::validSurfacePoint(p);
        const bool valid = present && (source.validity.empty() || source.validity[i]);
        if (!applyValidity) result.coordinatePresence.push_back(present);
        result.validity.push_back(valid?255:0);
        const bool showPoint = valid || (!applyValidity && present);
        result.points.push_back(showPoint ? mapping_.apply({p[0], p[1], p[2]}) : geometry::Point{-1, -1, -1});
    }
    return result;
}
std::vector<GeometryArrayEdit> TransformedGeometryView::coordinateEdits(const std::string& array,int64_t start,
    const std::vector<geometry::Point>& desired) const {
    const auto shown=points(array,start,desired.size()); // checks array/range and snapshot lifetime
    const auto inverse=mapping_.inverse();
    std::vector<GeometryArrayEdit> edits;
    for(size_t i=0;i<desired.size();++i) {
        if(desired[i]==shown[i])continue;
        auto canonical=inverse.apply(desired[i]);
        for(double v:canonical)if(!std::isfinite(v))throw std::invalid_argument("coordinate edit is not finite");
        GeometryArrayEdit edit{array,3*(start+int64_t(i)),{}};
        if(std::holds_alternative<TrackView>(source_)) {
            std::array<int32_t,3> integer;
            for(int k=0;k<3;++k) {
                const double v=std::round(canonical[k]);
                if(v<std::numeric_limits<int32_t>::min()||v>std::numeric_limits<int32_t>::max())throw std::overflow_error("track coordinate exceeds int32");
                integer[k]=int32_t(v);
            }
            edit.bytes=detail::scalarBytes<int32_t>(integer);
        } else edit.bytes=detail::scalarBytes<double>(canonical);
        edits.push_back(std::move(edit));
    }
    return edits;
}
void TransformedGeometryView::validateForWrite(const ObjectStore& db,const Txn& txn) const {
    const auto& pinned=revision();
    const auto head=db.currentGeometry(txn,pinned.objectUuid);
    const auto object=db.currentObjectRevision(txn,pinned.objectUuid);
    const auto read=std::visit([](const auto& view){return view.reference();},source_);
    if(!head||head->uuid!=pinned.uuid||head->contentHash!=pinned.contentHash||!object||!read||object->reference()!=*read)
        throw std::runtime_error("object changed; reopen its transformed view");
    checkVolumeMapping(db,txn,pinned.objectUuid,target_,targetScale_,mapping_);
}
CheckVolumeMappingOp TransformedGeometryView::checkMappingOperation() const {
    return {revision().objectUuid,target_,targetScale_,mapping_};
}
std::string TransformedGeometryView::writeCoordinates(ObjectStore& db,WriteTxn& txn,const std::string& array,int64_t start,
    const std::vector<geometry::Point>& desired,const std::vector<GeometryEdgeEdit>& edges) const {
    validateForWrite(db,txn);
    return db.editGeometry(txn,revision().objectUuid,coordinateEdits(array,start,desired),revision().uuid,edges);
}
std::string TransformedGeometryView::writeSurface(ObjectStore& db,WriteTxn& txn,int64_t row,int64_t column,int64_t rows,int64_t columns,
    const std::vector<geometry::SurfacePoint>& desired,const std::vector<GeometryEdgeEdit>& edges) const {
    validateForWrite(db,txn);
    return db.editGeometry(txn,revision().objectUuid,surfaceEdits(row,column,rows,columns,desired),revision().uuid,edges);
}
namespace {
geometry::SurfacePoint inverseSurfacePoint(const geometry::SurfacePoint& desired,
    const std::optional<geometry::SurfacePoint>& original,bool valid,const VolumeAffine& forward,const VolumeAffine& inverse,
    bool explicitCoordinate = false,bool preserveHidden = true) {
    const geometry::SurfacePoint missing{-1,-1,-1};
    if(desired==missing&&!explicitCoordinate&&!preserveHidden)return missing;
    // Compare retained hidden points in the same frame as the desired XYZ,
    // preserving their exact canonical bytes across float32 display rounding.
    if(original && geometry::validSurfacePoint(*original) && (valid || explicitCoordinate || desired!=missing)) {
        const auto p=forward.apply({(*original)[0],(*original)[1],(*original)[2]});
        const geometry::SurfacePoint shown{float(p[0]),float(p[1]),float(p[2])};
        if(desired==shown)return *original;
    }
    if(desired==missing&&!explicitCoordinate)
        return original && !valid && preserveHidden ? *original : missing;
    const auto p=inverse.apply({desired[0],desired[1],desired[2]});
    geometry::SurfacePoint result{float(p[0]),float(p[1]),float(p[2])};
    // A position the validity rule rejects in the canonical frame is missing there.
    return geometry::validSurfacePoint(result)?result:missing;
}
}
geometry::Fiber TransformedGeometryView::canonicalFiber(const geometry::Fiber& desired) const {
    const auto* fiber=std::get_if<FiberView>(&source_);
    if(!fiber)throw std::invalid_argument("not a fiber");
    if(!desired.controlPointIds.empty()&&desired.controlPointIds.size()!=desired.controlPoints.size())
        throw std::invalid_argument("fiber control point IDs do not match its control points");
    const auto stored=fiber->load();
    const auto inverse=mapping_.inverse();
    auto canonical=[&](const geometry::Point& wanted,const geometry::Point* original) {
        if(original&&mapping_.apply(*original)==wanted)return *original;
        const auto p=inverse.apply(wanted);
        for(double v:p)if(!std::isfinite(v))throw std::invalid_argument("fiber coordinate is not finite in the canonical frame");
        return p;
    };
    std::map<geometry::PointId,size_t> byId;
    for(size_t i=0;i<stored.controlPointIds.size();++i)byId.emplace(stored.controlPointIds[i],i);
    auto result=desired;
    for(size_t i=0;i<desired.controlPoints.size();++i) {
        const geometry::Point* original=nullptr;
        if(desired.controlPointIds.empty()) { if(i<stored.controlPoints.size())original=&stored.controlPoints[i]; }
        else if(const auto found=byId.find(desired.controlPointIds[i]);found!=byId.end())original=&stored.controlPoints[found->second];
        result.controlPoints[i]=canonical(desired.controlPoints[i],original);
    }
    for(size_t i=0;i<desired.linePoints.size();++i)
        result.linePoints[i]=canonical(desired.linePoints[i],i<stored.linePoints.size()?&stored.linePoints[i]:nullptr);
    return result;
}
geometry::PointCollection TransformedGeometryView::canonicalPointCollection(const geometry::PointCollection& desired) const {
    const auto* collection=std::get_if<PointCollectionView>(&source_);
    if(!collection)throw std::invalid_argument("not a point collection");
    if(desired.ids.size()!=desired.points.size())
        throw std::invalid_argument("point collection IDs do not match its points");
    const auto stored=collection->load();
    const auto inverse=mapping_.inverse();
    std::map<geometry::PointId,size_t> byId;
    for(size_t i=0;i<stored.ids.size();++i)byId.emplace(stored.ids[i],i);
    auto result=desired;
    for(size_t i=0;i<desired.points.size();++i) {
        const auto found=byId.find(desired.ids[i]);
        if(found!=byId.end()&&mapping_.apply(stored.points[found->second])==desired.points[i]) {
            result.points[i]=stored.points[found->second];
            continue;
        }
        result.points[i]=inverse.apply(desired.points[i]);
        for(double v:result.points[i])if(!std::isfinite(v))throw std::invalid_argument("point coordinate is not finite in the canonical frame");
    }
    return result;
}
geometry::Surface TransformedGeometryView::canonicalSurface(const geometry::Surface& desired,
    std::span<const uint8_t> retainedCoordinates) const {
    const auto* surface=std::get_if<SurfaceView>(&source_);
    if(!surface)throw std::invalid_argument("not a surface");
    if(desired.rows<0||desired.columns<0||size_t(desired.rows)*size_t(desired.columns)!=desired.points.size()||
       (!desired.validity.empty()&&desired.validity.size()!=desired.points.size()) ||
       (!retainedCoordinates.empty() && retainedCoordinates.size()!=desired.points.size()))
        throw std::invalid_argument("surface shape mismatch");
    const auto stored=surface->readTile(0,0,surface->rows(),surface->columns());
    if (!desired.coordinatePresence.empty()) desired.validateDraft();
    auto result=desired;result.scale=stored.scale;
    result.coordinatePresence.clear();
    // A same-shape surface without validity, presence or retained coordinates keeps the
    // stored mask: untouched masked vertices keep their hidden coordinates, filled ones unmask.
    const bool inheritedValidity=desired.rows==stored.rows&&desired.columns==stored.columns&&
        desired.validity.empty()&&desired.coordinatePresence.empty()&&retainedCoordinates.empty()&&!stored.validity.empty();
    if(inheritedValidity)result.validity=stored.validity;
    const auto inverse=mapping_.inverse();
    for(int64_t r=0;r<desired.rows;++r)for(int64_t c=0;c<desired.columns;++c) {
        const auto i=r*desired.columns+c;
        const bool exists=r<stored.rows&&c<stored.columns;
        const bool explicitCoordinate = desired.coordinatePresence.empty()
            ? ((!desired.validity.empty() && desired.validity[i]) || (!retainedCoordinates.empty() && retainedCoordinates[i]))
            : desired.coordinatePresence[i] != 0;
        result.points[i]=inverseSurfacePoint(desired.points[i],exists?std::optional(stored.points[r*stored.columns+c]):std::nullopt,
            exists&&stored.valid(r,c),mapping_,inverse,explicitCoordinate,inheritedValidity);
        if(inheritedValidity&&!result.validity[i]&&desired.points[i]!=geometry::SurfacePoint{-1,-1,-1}&&
           geometry::validSurfacePoint(result.points[i]))
            result.validity[i]=255;
    }
    result.validate();return result;
}
std::vector<GeometryArrayEdit> TransformedGeometryView::surfaceEdits(int64_t row,int64_t column,int64_t rows,int64_t columns,
    const std::vector<geometry::SurfacePoint>& desired,const std::vector<uint8_t>* validity,
    const std::vector<uint8_t>* clearMaskedCoordinates, std::span<const uint8_t> retainedCoordinates) const {
    const auto* surface=std::get_if<SurfaceView>(&source_);
    if(!surface)throw std::invalid_argument("not a surface");
    auto stored=surface->readTile(row,column,rows,columns);
    if(clearMaskedCoordinates&&int64_t(clearMaskedCoordinates->size())!=surface->rows()*surface->columns())
        throw std::invalid_argument("surface coordinate-clear mask shape mismatch");
    if(!retainedCoordinates.empty() && int64_t(retainedCoordinates.size())!=rows*columns)
        throw std::invalid_argument("surface retained coordinate tile shape mismatch");
    if(validity) {
        const auto gridColumns=surface->columns();
        if(int64_t(validity->size())!=surface->rows()*gridColumns)throw std::invalid_argument("surface validity shape mismatch");
        stored.validity.resize(size_t(rows*columns));
        for(int64_t r=0;r<rows;++r)for(int64_t c=0;c<columns;++c)
            stored.validity[size_t(r*columns+c)]=(*validity)[size_t((row+r)*gridColumns+column+c)];
    }
    if(desired.size()!=stored.points.size())throw std::invalid_argument("surface edit shape mismatch");
    const auto inverse=mapping_.inverse();
    std::vector<GeometryArrayEdit> edits;
    for(int64_t r=0;r<rows;++r)for(int64_t c=0;c<columns;++c) {
        const auto i=r*columns+c;
        const auto offset=(row+r)*surface->columns()+column+c;
        const bool clearHidden=validity&&clearMaskedCoordinates&&(*clearMaskedCoordinates)[offset]!=0&&
            stored.validity[i]==0&&desired[i]==geometry::SurfacePoint{-1,-1,-1};
        const bool retained = !retainedCoordinates.empty() && retainedCoordinates[i];
        const bool explicitCoordinate = retained || (validity && stored.validity[i]);
        const auto point=inverseSurfacePoint(desired[i],stored.points[i],stored.valid(r,c),mapping_,inverse,
            explicitCoordinate,!clearHidden);
        const bool pointChanged=point!=stored.points[i];
        // Filling a masked vertex unmasks it even when its hidden coordinates already match.
        const bool unmask=!validity&&!retained&&!stored.validity.empty()&&!stored.validity[i]&&
            desired[i]!=geometry::SurfacePoint{-1,-1,-1}&&geometry::validSurfacePoint(point);
        if(!pointChanged&&!unmask)continue;
        if(pointChanged)edits.push_back({"points",offset*3,detail::scalarBytes<float>(point)});
        if(unmask)edits.push_back({"valid",offset,{255}});
    }
    return edits;
}
} // namespace vc::objects
