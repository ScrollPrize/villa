#include "TestSupport.hpp"
#include "vc_object_store/objects/TransactionJson.hpp"
#include "vc_object_store/objects/GeometryCoordinates.hpp"
#include "vc_object_store/objects/ObjectStore.hpp"
#include "vc_object_store/objects/StoreReader.hpp"
#include "vc_object_store/objects/SurfaceGrid.hpp"
#include "vc_object_store/store/GeometryViews.hpp"
#include "vc_object_store/objects/VolumeUmbilicus.hpp"
#include "vc_object_store/objects/UmbilicusFile.hpp"
#include "vc_object_store/objects/AttachedDocument.hpp"
#include "vc_object_store/objects/ObjectStoreSession.hpp"
#include <fstream>
#include "vc_object_store/Uuid.hpp"
#include "vc_object_store/geometry/ArrayBytes.hpp"
#include <iostream>
using namespace vc::objects;
int main() try {
    TemporaryDirectory directory;OpenOptions options;options.author="transform-test";
    auto db=ObjectStore::create(directory.path/"transforms.vcobj",options);
    {
        auto separate=ObjectStore::create(directory.path/"choice-race.vcobj",options);
        {auto w=separate.write();separate.registerVolumeTransform(w,"a","b",VolumeAffine{},"route");w.commit();}
        TransactionRequest first,second;
        {auto r=separate.read();LocalStoreReader reader(separate,r);const auto status=reader.status();
            for(auto* request:{&first,&second}) {
                request->requestUuid=util::newUuid();request->storeUuid=status.storeUuid;
                request->generation=status.generation;request->author="transform-test";
                const auto path=reader.volumeTransforms().resolve("a","b").resolved().path;
                chooseVolumeTransformRequest(reader,*request,"a","b",path);
            }
        }
        separate.submit(first);
        mustFail([&]{separate.submit(second);});
        auto r=separate.read();require(separate.volumeTransforms(r).choices.size()==1,
            "concurrent route-choice creation preserves one selection");
    }
    std::string fiber,track,surface,points,umbilicus,registration;
    VolumeAffine matrix;matrix(0,0)=2;matrix(0,1)=.5;matrix(0,3)=10;matrix(2,3)=20;
    {
        auto txn=db.write();
        registration=db.registerVolumeTransform(txn,"a","b",matrix,"scan registration");
        VolumeAffine translated;
        translated(0,3)=-3; translated(2,3)=-3;
        db.registerVolumeTransform(txn,"a","negative",translated,"negative target coordinates");
        translated(1,3)=-3;
        db.registerVolumeTransform(txn,"a","sentinel",translated,"all-negative target coordinates");
        bool pending=false;
        try { (void)db.volumeTransforms(txn); } catch(const std::runtime_error&) { pending=true; }
        require(pending,"new registrations must have a published revision before resolving views");
        auto add=[&](const std::string& kind,const vc::geometry::Geometry& geometry){
            ObjectRecord r;r.kind=kind;r.meta=R"({"coordinates":{"volume_uuid":"a","scale_factor":1}})";
            auto id=db.upsertObject(txn,r);db.putGeometry(txn,id,vc::geometry::encode(geometry));return id;
        };
        vc::geometry::Fiber f;f.controlPoints={{0,0,0},{3,0,0}};fiber=add("fiber",f);
        vc::geometry::Track t;t.points={{0,0,0},{3,0,0}};track=add("track",t);
        vc::geometry::PointCollection pcl;pcl.ids={17};pcl.points={{1,2,3}};points=add("point_collection",pcl);
        vc::geometry::Umbilicus u;u.points={{1,2,3},{2,3,4}};umbilicus=add("umbilicus",u);
        vc::geometry::Surface s;s.rows=s.columns=2;s.points={{0,0,1},{2,0,1},{0,2,1},{2,2,1}};surface=add("surface",s);
        txn.commit();
    }
    {
        auto txn=db.read();ObjectSelection select;select.kind="fiber";select.volume="b";select.minLength=5.5;
        require(db.selectObjects(txn,select).size()==1,"target-space length includes registered fiber");
        select.minLength=6.5;require(db.selectObjects(txn,select).empty(),"length threshold in target space");
        select.minLength.reset();select.orderBy="length_desc";
        const auto ordered=db.selectObjects(txn,select);
        require(ordered.size()==1&&ordered.front().volumeLength==db.geometryLengthInVolume(txn,fiber,"b"),
                "registered rows carry the target length they were ordered by");
        auto upper=fiber;
        for(auto& c:upper) if(c>='a'&&c<='f')c=char(c-'a'+'A');
        select.afterUuid=upper;select.afterLength=ordered.front().volumeLength;
        require(db.selectObjects(txn,select).empty(),"length cursor accepts uppercase UUID");
        select.orderBy="uuid";select.afterLength.reset();
        require(db.selectObjects(txn,select).empty(),"volume cursor accepts uppercase UUID");
        // A reader measures the same lengths from the array bytes it reads.
        const LocalStoreReader reader(db,txn);
        require(reader.geometryLengthInVolume(fiber,"b")==db.geometryLengthInVolume(txn,fiber,"b")&&
                reader.geometryLengthInVolume(track,"b",.5)==db.geometryLengthInVolume(txn,track,"b",.5),"reader lengths");
        mustFail([&]{(void)reader.geometryLengthInVolume(surface,"b");});
        SurfaceProximityQuery query;query.volume="b";query.point={12.5,1,21.5};query.tolerance=.51;
        const auto hits=db.nearestSurfaces(txn,query);require(hits.size()==1,"registered nearest surface");
        require(std::abs(hits.front().distance-.5)<1e-10,"target-space Euclidean distance");
        // At half resolution (a pyramid level) the query and hit are in half-scale voxels.
        query.targetScale=.5;query.point={6.25,.5,10.75};query.tolerance=.26;
        const auto half=db.nearestSurfaces(txn,query);
        require(half.size()==1&&std::abs(half.front().distance-.25)<1e-10,"proximity at a target scale");
        RegionOptions region;region.volume="b";region.kind="fiber";
        RegionSlice slice;slice.origin={13,0,20};slice.localBounds={-4,-1,-1,4,1,1};
        const auto runs=db.geometryRegion(txn,slice,region);require(runs.complete()&&runs.runs.size()==1,"registered region intersection");
        require(runs.runs.front().points.front()==std::array<double,3>{10,0,20},"runs use target coordinates");
        region.targetScale=.5;slice.origin={6.5,0,10};slice.localBounds={-2,-.5,-.5,2,.5,.5};
        const auto halfRuns=db.geometryRegion(txn,slice,region);
        require(halfRuns.complete()&&halfRuns.runs.size()==1&&halfRuns.runs.front().points.front()==std::array<double,3>{5,0,10},
                "regions at a target scale");
        // A registered surface cut by x'=13 and clipped to y in [0.5,1.5]: both
        // run ends are interpolated inside the mesh, already in target space.
        RegionOptions surfaces;surfaces.volume="b";surfaces.kind="surface";
        RegionSlice cut;cut.origin={13,1,21};cut.u={0,1,0};cut.v={0,0,1};cut.normal={1,0,0};cut.localBounds={-.5,-1,-1,.5,1,1};
        auto clippedEnds=[&](double scale){
            const auto found=db.geometryRegion(txn,cut,surfaces);
            require(found.complete()&&found.runs.size()==1&&found.runs.front().points.size()>=2,"registered surface cut");
            for(const auto& p:{found.runs.front().points.front(),found.runs.front().points.back()})
                require(std::abs(p[0]-13*scale)<1e-9&&std::abs(p[2]-21*scale)<1e-9&&
                        (std::abs(p[1]-.5*scale)<1e-9||std::abs(p[1]-1.5*scale)<1e-9),"clipped surface run ends are mapped once");
        };
        clippedEnds(1);
        surfaces.targetScale=.5;cut.origin={6.5,.5,10.5};cut.localBounds={-.25,-.5,-.5,.25,.5,.5};
        clippedEnds(.5);
    }
    std::optional<int64_t> objectVersion;std::string geometryRevision;
    std::vector<GeometryArrayEdit> changes;
    {
        GeometrySnapshot snapshot(db);const auto view=snapshot.track(track).viewTransformedAt("b");
        require(snapshot.pointCollection(points).viewTransformedAt("b").points("points",0,1).front()==std::array<double,3>{13,2,23},"point collections share transformed accessor");
        require(snapshot.umbilicus(umbilicus).viewTransformedAt("b").points("points",0,1).front()==std::array<double,3>{13,2,23},"umbilici share transformed accessor");
        require(snapshot.fiber(fiber).viewTransformedAt("b").points("control_points",0,2).back()==std::array<double,3>{16,0,20},"fibers share transformed accessor");
        {
            // A whole edited fiber back to canonical coordinates: shown points keep
            // their exact stored values by ID; moved and inserted ones map back.
            const auto fiberView=snapshot.fiber(fiber);const auto shown=fiberView.viewTransformedAt("b");
            const auto ids=fiberView.controlPointIds(0,2);
            vc::geometry::Fiber edited;
            edited.controlPoints={shown.points("control_points",0,2)[1],{12,0,20},{14,1,21}};
            edited.controlPointIds={ids[1],ids[0],ids[1]+100};
            const auto canonical=shown.canonicalFiber(edited);
            require(canonical.controlPoints[0]==std::array<double,3>{3,0,0},"unchanged control point keeps its canonical value");
            require(canonical.controlPoints[1]==std::array<double,3>{1,0,0},"moved control point maps through the inverse");
            const auto back=matrix.apply(canonical.controlPoints[2]);
            require(std::abs(back[0]-14)<1e-12&&std::abs(back[1]-1)<1e-12&&std::abs(back[2]-21)<1e-12,"inserted control point maps back");
            require(canonical.controlPointIds==edited.controlPointIds,"control point IDs are kept");
        }
        {
            // The same for a point collection, matched by stable point ID.
            const auto collectionView=snapshot.pointCollection(points);const auto shown=collectionView.viewTransformedAt("b");
            vc::geometry::PointCollection edited;
            edited.ids={collectionView.ids(0,1).front(),99};
            edited.points={shown.points("points",0,1).front(),{14,1,21}};
            const auto canonical=shown.canonicalPointCollection(edited);
            require(canonical.points[0]==collectionView.points(0,1).front(),"unchanged point keeps its canonical value");
            const auto back=matrix.apply(canonical.points[1]);
            require(std::abs(back[0]-14)<1e-12&&std::abs(back[1]-1)<1e-12&&std::abs(back[2]-21)<1e-12,"new point maps back");
            require(canonical.ids==edited.ids,"point IDs are kept");
        }
        require(snapshot.pointCollection(points).ids(0,1).front()==17,"stable point IDs remain canonical");
        require(snapshot.track(track).points(1,1).front()[0]==3,"requesting view never changes canonical geometry");
        bool unavailable=false;try{snapshot.track(track).viewTransformedAt("missing");}catch(const std::exception&){unavailable=true;}
        require(unavailable,"unavailable target is explicit");
        require(view.points("points",0,2).back()==std::array<double,3>{16,0,20},"floating track view");
        const auto tile=snapshot.viewTransformedAt(surface,"b").readTile(0,0,1,2);
        require(tile.points.size()==2&&tile.validity[0],"bounded surface tile");
        const auto surfaceView=snapshot.surface(surface).viewTransformedAt("b");
        require(surfaceView.surfaceEdits(0,0,1,2,{{10,0,21},{14,0,21}}).empty(),"surface no-op keeps canonical bytes");
        const auto surfaceChanges=surfaceView.surfaceEdits(0,0,1,1,{{12,0,21}});
        require(surfaceChanges.size()==1,"surface inverse edits supplied by store");
        const auto changedPoint=vc::objects::xyzFromBytes<float>(surfaceChanges.front().bytes).front();
        require(changedPoint==std::array<float,3>{1,0,1},"surface inverse uses registration");
        const auto negative=snapshot.surface(surface).viewTransformedAt("negative");
        require(negative.readTile(0,0,1,1).validity[0],"negative target coordinate remains valid");
        const auto negativeEdit=negative.surfaceEdits(0,0,1,1,{{-1,0,-1}});
        require(negativeEdit.size()==1 && vc::objects::xyzFromBytes<float>(negativeEdit[0].bytes).front()==
            std::array<float,3>{2,0,2},"target components equal to -1 do not delete a vertex");
        const auto deleted=negative.surfaceEdits(0,0,1,1,{{-1,-1,-1}});
        require(deleted.size()==1 && vc::objects::xyzFromBytes<float>(deleted[0].bytes).front()==
            std::array<float,3>{-1,-1,-1},"full missing sentinel deletes a vertex");
        vc::geometry::Surface explicitValid;
        explicitValid.rows=explicitValid.columns=1;
        explicitValid.points={{-1,-1,-1}};
        explicitValid.validity={255};
        const auto sentinel=snapshot.surface(surface).viewTransformedAt("sentinel");
        require(sentinel.canonicalSurface(explicitValid).points.front()==std::array<float,3>{2,2,2},
            "an explicitly valid full-surface point may coincide with the display sentinel");
        changes=surfaceChanges;objectVersion=surfaceView.version();geometryRevision=surfaceView.revision().uuid;
        snapshot.close();
        bool closed=false;try{view.points("points",0,1);}catch(const std::exception&){closed=true;}require(closed,"snapshot lifetime retained");
    }
    {
        GeometrySnapshot snapshot(db);const auto view=snapshot.surface(surface).viewTransformedAt("b");
        auto txn=db.writeNumbered({{surface,objectVersion}});view.validateForWrite(db,txn);
        db.editGeometry(txn,surface,changes,geometryRevision);txn.commit();
    }
    GeometrySnapshot pinned(db);const auto stale=pinned.surface(surface).viewTransformedAt("b");
    require(stale.canonical().index()==3&&std::get<SurfaceView>(stale.canonical()).vertex(0,0)==vc::geometry::SurfacePoint{1,0,1},
            "the inverse edit lands in canonical coordinates");
    {
        auto txn=db.write();db.registerVolumeTransform(txn,"a","b",VolumeAffine::scale(3),"alternative");txn.commit();
        auto check=db.read();bool changed=false;
        try{stale.validateForWrite(db,check);}catch(const std::exception& error){changed=std::string(error.what()).find("registration")!=std::string::npos;}
        require(changed,"a view refuses writes after its registration changed");
        pinned.close();
        auto read=db.read();const auto context=db.volumeTransforms(read);const auto conflict=context.resolve("a","b");
        require(conflict.status==vcr::catalog::TransformStatus::Ambiguous,"conflicting store registrations");
        bool ambiguous=false;try{GeometrySnapshot(db,read).surface(surface).viewTransformedAt("b");}catch(const std::exception&){ambiguous=true;}
        require(ambiguous,"ambiguous target cannot silently choose a view");
        require(!context.toVolume(nlohmann::json::parse(db.objectByUuid(read,fiber)->meta),"b"),"ambiguous object stays unavailable");
    }
    {
        // A choice settles the ambiguity; choosing again updates the same record.
        std::vector<std::vector<std::string>> paths;
        {auto read=db.read();for(const auto& c:db.volumeTransforms(read).graph.resolve("a","b").candidates)paths.push_back(c.path);}
        require(paths.size()==2,"two candidate routes");
        const auto choice=vc::objects::util::newUuid();
        {auto txn=db.writeNumbered({{choice,std::nullopt}});require(db.chooseVolumeTransform(txn,"a","b",paths[1],choice)==choice,"choice takes the given uuid");txn.commit();}
        {auto read=db.read();require(db.volumeTransforms(read).resolve("a","b").status==vcr::catalog::TransformStatus::Resolved,"a choice resolves the pair");}
        {auto read=db.read();const auto head=db.currentVersion(read,choice);
         auto txn=db.writeNumbered({{choice,head}});require(db.chooseVolumeTransform(txn,"a","b",paths[0])==choice,"choosing again updates the choice");txn.commit();}
        auto read=db.read();
        require(db.volumeTransforms(read).resolve("a","b").resolved().path==paths[0],"the latest choice wins");
        // One choice settles both directions: b -> a follows the chosen route backwards.
        const auto context=db.volumeTransforms(read);
        const auto back=context.resolve("b","a");
        require(back.status==vcr::catalog::TransformStatus::Resolved,"the reverse direction resolves through the choice");
        require(back.resolved().path.size()==1&&back.resolved().path[0]=="inverse:"+paths[0][0],"the reverse route is the choice inverted");
        const auto forward=context.resolve("a","b").resolved().forward;
        require(forward.equivalent(back.resolved().inverse)&&(forward*back.resolved().forward).equivalent(VolumeAffine{}),
                "a point mapped a -> b -> a returns to itself");
        bool reverseChosen=false;
        for(const auto& related:context.related("a"))if(related.volume=="b")reverseChosen=related.chosen&&*related.chosen==back.resolved().path;
        require(reverseChosen,"the reverse pair reports the implied choice");
        require(!context.chosen("a","c")&&!context.chosen("c","a"),"unrelated pairs have no choice");
    }
    {
        // An explicit reverse choice wins over the implied one.
        std::vector<std::vector<std::string>> paths;
        {auto read=db.read();for(const auto& c:db.volumeTransforms(read).graph.resolve("b","a").candidates)paths.push_back(c.path);}
        require(paths.size()==2,"two candidate reverse routes");
        const auto implied=[&]{auto read=db.read();return db.volumeTransforms(read).resolve("b","a").resolved().path;}();
        const auto other=paths[0]==implied?paths[1]:paths[0];
        {auto txn=db.write();db.chooseVolumeTransform(txn,"b","a",other);txn.commit();}
        auto read=db.read();const auto context=db.volumeTransforms(read);
        require(context.resolve("b","a").resolved().path==other,"an explicit reverse choice is used");
        require(context.resolve("a","b").resolved().path!=other,"the forward choice is unchanged");
        const auto choice=volumeTransformChoice(db,read,"b","a");
        require(choice.has_value(),"the explicit reverse choice is stored");
        {auto txn=db.writeNumbered({{choice->uuid,db.currentVersion(read,choice->uuid)}});db.retireObject(txn,choice->uuid);txn.commit();}
        {auto after=db.read();require(db.volumeTransforms(after).resolve("b","a").resolved().path==implied,"retiring it restores the implied choice");}
        // A b -> a registration equal to the chosen route's inverse folds the
        // implied route into it; the related listing names the listed route.
        {auto txn=db.write();db.registerVolumeTransform(txn,"b","a",context.resolve("a","b").resolved().inverse,"reverse scan");txn.commit();}
        auto after=db.read();const auto folded=db.volumeTransforms(after);
        require(folded.resolve("b","a").resolved().path==implied,"the implied route still resolves");
        bool listed=false;
        for(const auto& related:folded.related("a"))if(related.volume=="b") {
            require(related.chosen.has_value()&&*related.chosen!=implied,"the implied route is reported as the listed route");
            for(const auto& route:related.routes)if(route.path==*related.chosen)listed=route.forward.equivalent(folded.resolve("b","a").resolved().forward);
        }
        require(listed,"the reported route is a listed route with the choice's mapping");
    }
    {
        // A volume's one umbilicus, read in its voxels; importing another replaces it.
        ObjectRecord first;first.kind="umbilicus";first.name="first";first.uuid=vc::objects::util::newUuid();
        first.meta=R"({"coordinates":{"volume_uuid":"c","scale_factor":2}})";
        vc::geometry::Umbilicus u;u.points={{2,4,6},{4,6,8}};
        {auto txn=db.writeNumbered({{first.uuid,std::nullopt}});setVolumeUmbilicus(db,txn,"c",first,u);txn.commit();}
        {
            auto read=db.read();const auto found=volumeUmbilicus(LocalStoreReader(db,read),{"c"});
            require(found&&found->uuid==first.uuid&&found->points.front()==std::array<double,3>{1,2,3},
                    "the volume's umbilicus in its voxels");
            require(found->version.version==db.currentVersion(read,first.uuid)&&found->version.objectUuid==first.uuid&&
                    found->version.generation==db.status(read).generation,"the umbilicus carries the version read");
            require(!volumeUmbilicus(LocalStoreReader(db,read),{"d"}),"a volume without one has none");
        }
        auto second=first;second.uuid=vc::objects::util::newUuid();second.name="second";
        TransactionContext pins;
        {
            auto read=db.read();const auto replaced=volumeUmbilici(LocalStoreReader(db,read),"c");
            require(replaced.size()==1&&replaced[0].uuid==first.uuid,"the replacement expects the umbilicus it replaces");
            pins.expectedObjects={{first.uuid,db.currentObjectRevision(read,first.uuid)->reference()},{second.uuid,std::nullopt}};
        }
        {auto txn=db.write(pins);setVolumeUmbilicus(db,txn,"c",second,u);txn.commit();}
        {
            auto read=db.read();
            require(volumeUmbilicus(LocalStoreReader(db,read),{"c"})->uuid==second.uuid&&db.objectByUuid(read,first.uuid)->retired,
                    "importing replaces the volume's umbilicus");
        }
        {
            // The winding direction and who states it, in a write transaction.
            ObjectRecord stated;
            {auto read=db.read();stated=volumeUmbilici(LocalStoreReader(db,read),"c").front();}
            require(!umbilicusWindingHandedness(stated)&&umbilicusWindingHandednessSource(stated).empty(),"an umbilicus states no winding direction of its own");
            {auto txn=db.write();setUmbilicusWindingHandedness(db,txn,stated,-1,"catalog S/c");txn.commit();}
            auto read=db.read();const auto found=volumeUmbilicus(LocalStoreReader(db,read),{"c"});
            require(found&&found->windingHandedness==-1&&found->windingHandednessSource=="catalog S/c","the winding direction is kept with its source");
            bool refused=false;
            try{auto txn=db.write();setUmbilicusWindingHandedness(db,txn,stated,2,"manual");}catch(const std::invalid_argument&){refused=true;}
            require(refused,"a winding direction is +1 or -1");
            refused=false;
            try{auto txn=db.write();setUmbilicusWindingHandedness(db,txn,stated,1,"");}catch(const std::invalid_argument&){refused=true;}
            require(refused,"a winding direction names who states it");
        }
        auto elsewhere=first;elsewhere.uuid=vc::objects::util::newUuid();
        elsewhere.meta=R"({"coordinates":{"volume_uuid":"d","scale_factor":1}})";
        bool refused=false;
        try{auto txn=db.writeNumbered({{elsewhere.uuid,std::nullopt}});setVolumeUmbilicus(db,txn,"c",elsewhere,u);}
        catch(const std::invalid_argument&){refused=true;}
        require(refused,"an umbilicus bound elsewhere is not made a volume's umbilicus");
        auto extra=first;extra.uuid=vc::objects::util::newUuid();
        {auto txn=db.write();db.upsertObject(txn,extra);db.putGeometry(txn,extra.uuid,vc::geometry::encode(u));txn.commit();}
        bool several=false;
        try{auto read=db.read();(void)volumeUmbilicus(LocalStoreReader(db,read),{"c"});}catch(const std::runtime_error&){several=true;}
        require(several,"several umbilici for one volume are refused");
    }
    {
        // Binding declares a frame once; a conflicting declaration is refused.
        std::string loose;
        {auto txn=db.write();ObjectRecord r;r.kind="fiber";loose=db.upsertObject(txn,r);txn.commit();}
        {auto txn=db.write();db.bindGeometryCoordinates(txn,loose,"c",2);txn.commit();}
        {auto txn=db.write();db.bindGeometryCoordinates(txn,loose,"c",2);txn.commit();}
        auto read=db.read();const auto meta=nlohmann::json::parse(db.objectByUuid(read,loose)->meta);
        require(meta["coordinates"]==vc::objects::volumeCoordinates("c",2)&&!meta.contains("coordinate_binding"),"bound coordinates");
        bool conflict=false;
        try{auto txn=db.write();db.bindGeometryCoordinates(txn,loose,"c",4);}
        catch(const std::invalid_argument&){conflict=true;}
        require(conflict,"a different frame is refused");
    }
    {
        // The store keeps a surface's area with its geometry; vertices without
        // coordinates drop their triangles.
        vc::geometry::Surface large;large.rows=1800;large.columns=640;
        for(int64_t r=0;r<large.rows;++r)for(int64_t c=0;c<large.columns;++c)
            large.points.push_back({float(c)*1.25f,float(r),1.f});
        large.points[size_t(5*large.columns+7)]={-1,-1,-1};
        std::string uuid;
        {auto txn=db.write();ObjectRecord r;r.kind="surface";r.meta=R"({"coordinates":{"volume_uuid":"a","scale_factor":1}})";
         uuid=db.upsertObject(txn,r);db.putGeometry(txn,uuid,vc::geometry::encode(large));txn.commit();}
        const auto whole=vc::geometry::surfaceGridArea(large.rows,large.columns,
            [&](int64_t r,int64_t c)->const vc::geometry::SurfacePoint&{return large.vertex(r,c);},
            [&](int64_t r,int64_t c){return vc::geometry::validSurfacePoint(large.vertex(r,c));});
        auto read=db.read();
        auto restored=large;restored.points[size_t(5*large.columns+7)]={7*1.25f,5,1.f};
        const auto complete=vc::geometry::surfaceGridArea(restored.rows,restored.columns,
            [&](int64_t r,int64_t c)->const vc::geometry::SurfacePoint&{return restored.vertex(r,c);},
            [](int64_t,int64_t){return true;});
        require(complete-whole==3.75,"a missing vertex drops its six triangles");
        require(db.objectByUuid(read,uuid)->surface->area==whole,"the store keeps the area with the geometry");
        const auto head=db.currentGeometry(read,uuid)->uuid;
        // A record write keeps it; an edit restoring the vertex adds its triangles.
        {auto txn=db.write();auto r=*db.objectByUuid(txn,uuid);r.name="renamed";r.surface->area=0;db.upsertObject(txn,r);txn.commit();}
        require(db.objectByUuid(db.read(),uuid)->surface->area==whole,"a record write keeps the store's area");
        {auto txn=db.write();const std::array<float,3> vertex{7*1.25f,5,1.f};
         db.editGeometry(txn,uuid,{{"points",(5*large.columns+7)*3,vc::objects::detail::scalarBytes(std::span<const float>(vertex))}},head);
         txn.commit();}
        {auto r=db.read();const auto area=db.objectByUuid(r,uuid)->surface->area;
         require(std::abs(area-complete)<=1e-12*complete,"an edit updates the area by its cells' change");}
    }
    for(const auto policy:{HistoryMode::On,HistoryMode::Off}) {
        // Importing an umbilicus file: the store reads it, decides its frame
        // against the volume, and replaces the volume's umbilicus.
        const auto storePath=directory.path/(policy==HistoryMode::On ? "umbilicus-import.vcobj" : "umbilicus-direct.vcobj");
        auto importOptions=options; importOptions.history=policy;
        {auto created=ObjectStore::create(storePath,importOptions);}
        ObjectStoreSession session;const auto attachment=session.attach(storePath,importOptions);
        const auto write=[&](const std::string& name,const std::string& text){
            const auto path=directory.path/name;std::ofstream(path)<<text;return path;};
        const auto stamped=readUmbilicusFile(write("stamped.json",
            R"({"points":[[0,10,20],[400,12,22]],"metadata":{"volume_width":200,"volume_height":200,"volume_slices":800}})"));
        require(stamped.points.front()==std::array<double,3>{20,10,0}&&stamped.volumeSlices==800,"a stamped file reads XYZ with its frame");
        const UmbilicusTargetGrid half{{100,100,400},std::nullopt};
        const auto binding=umbilicusBinding(stamped,half,std::nullopt);
        require(!binding.refusal&&!binding.confirm&&binding.storedUnitsPerVoxel==2.0,"a stamped grid binds as stated");
        importVolumeUmbilicus(session,attachment,"v",stamped,*binding.storedUnitsPerVoxel,"stamped",{{"tool","test"}});
        auto found=volumeUmbilicus(session,attachment,{"v"});
        require(found && found->version.version > 0 && !found->version.generation.empty(),
                "umbilici carry ordinary numbered versions with or without retained history");
        require(found&&found->name=="stamped"&&found->points.front()==std::array<double,3>{10,5,0},"imported in the volume's voxels");
        require(volumeUmbilicus(session,attachment,{"v",0.5})->points.front()==std::array<double,3>{5,2.5,0},
                "an umbilicus is read at a scale of the volume's voxels");
        const auto plain=readUmbilicusFile(write("plain.txt","# z, y, x\n0, 10, 20\n390, 12, 22\n"));
        const auto asked=umbilicusBinding(plain,half,std::nullopt);
        require(!asked.refusal&&asked.confirm,"an unstamped file is confirmed");
        importVolumeUmbilicus(session,attachment,"v",plain,1.0,"plain",{{"tool","test"}});
        found=volumeUmbilicus(session,attachment,{"v"});
        require(found&&found->name=="plain","importing again replaces the volume's umbilicus");
        {
            // The same as a checked request through a session.
            ObjectRecord record;
            session.readStore(attachment,[&](const StoreReader& reader,const auto&){record=volumeUmbilici(reader,"v").front();});
            auto request=session.newRequest(attachment);
            setUmbilicusWindingHandednessRequest(request,record,1,"manual");
            session.submitDurably(attachment,request);
            found=volumeUmbilicus(session,attachment,{"v"});
            require(found&&found->windingHandedness==1&&found->windingHandednessSource=="manual","a request states the winding direction by hand");
        }
        const auto malformed=readUmbilicusFile(write("bad.json",R"({"points":[[0,1,2]],"metadata":{"volume_width":-5}})"));
        require(umbilicusBinding(malformed,half,std::nullopt).refusal.has_value(),"malformed frame metadata is refused");
        require(umbilicusBinding(stamped,{{150,150,600},std::nullopt},std::nullopt).refusal.has_value(),
                "a stamped grid that is no rescale of the volume is refused");
    }
    for(const auto policy:{HistoryMode::On,HistoryMode::Off}) {
        // A volume's point collections: written in its voxels, revised keeping
        // point identity, retired; read through views (here a registration).
        const auto storePath=directory.path/(policy==HistoryMode::On ? "collections.vcobj" : "collections-direct.vcobj");
        auto collectionOptions=options; collectionOptions.history=policy;
        std::string collectionRegistration;
        {auto created=ObjectStore::create(storePath,collectionOptions);
         auto txn=created.write();collectionRegistration=created.registerVolumeTransform(txn,"w","w2",VolumeAffine::scale(2),"twice");txn.commit();}
        ObjectStoreSession session;const auto attachment=session.attach(storePath,collectionOptions);
        AttachedCollection collection;collection.uuid=vc::objects::util::newUuid();collection.name="seeds";
        collection.points.ids={4,9};collection.points.points={{1,2,3},{4,5,6}};
        collection.annotations=nlohmann::json::array({{{"wind_a",1}},{{"wind_a",2}}});
        collection.source={{"color",{1,0,0}}};
        writeVolumeCollections(session,attachment,{"w"},{collection},{});
        auto found=volumeCollections(session,attachment,{"w"});
        require(found.size()==1&&found[0].name=="seeds"&&found[0].points.ids==std::vector<vc::geometry::PointId>{4,9}&&
                found[0].points.points[1]==std::array<double,3>{4,5,6}&&found[0].annotations[1]["wind_a"]==2&&
                found[0].source["color"]==nlohmann::json({1,0,0}),"a volume's collection reads back as written");
        const auto registered=volumeCollections(session,attachment,{"w2"});
        require(registered.size()==1&&registered[0].points.points[0]==std::array<double,3>{2,4,6},
                "collections are read through a registration");
        collection.points.points[0]={7,8,9};
        writeVolumeCollections(session,attachment,{"w"},{collection},{});
        found=volumeCollections(session,attachment,{"w"});
        require(found.size()==1&&found[0].points.points[0]==std::array<double,3>{7,8,9}&&found[0].points.ids[1]==9,
                "a revision keeps point identity");
        // Attached data (a surface's corrections) is no volume collection.
        ObjectRecord surface;surface.kind="surface";surface.uuid=vc::objects::util::newUuid();
        surface.meta=R"({"coordinates":{"volume_uuid":"w","scale_factor":1}})";
        auto create=session.newRequest(attachment);create.expectedObjects[surface.uuid]=std::nullopt;
        create.operations.push_back(CreateObjectOp{objectRecordJson(surface)});session.submit(attachment,create);
        AttachedCollection corrections=collection;corrections.uuid=vc::objects::util::newUuid();
        auto correctionSnapshot=attachedCollections(session,attachment,surface.uuid,"corrections");
        replaceAttachedCollections(session,attachment,correctionSnapshot,{corrections},volumeCoordinates("w",1));
        auto uppercase=surface.uuid;std::transform(uppercase.begin(),uppercase.end(),uppercase.begin(),[](unsigned char c){return std::toupper(c);});
        require(attachedCollections(session,attachment,uppercase,"corrections").collections.front().uuid==corrections.uuid,
                "attachment readers use canonical opposite endpoints");
        auto staleCorrections = correctionSnapshot;
        session.editCurrent(attachment, {corrections.uuid}, [&](const StoreReader& reader, const auto&) {
            auto record = reader.currentObject(corrections.uuid)->record; record.name = "concurrent edit";
            std::vector<TransactionOperation> edits{UpdateObjectOp{objectRecordJson(record)}};
            for (const auto& edge : attachments(reader, surface.uuid, "corrections")) edits.push_back(RetainRelationshipOp{edge.uuid});
            return edits;
        });
        mustFail([&]{replaceAttachedCollections(session,attachment,staleCorrections,{corrections},volumeCoordinates("w",1));});
        require(staleCorrections.owner == correctionSnapshot.owner, "a rejected edit preserves the loaded correction baseline");
        correctionSnapshot=attachedCollections(session,attachment,surface.uuid,"corrections");
        staleCorrections=correctionSnapshot;
        auto secondCorrection=corrections;secondCorrection.uuid=vc::objects::util::newUuid();
        replaceAttachedCollections(session,attachment,correctionSnapshot,{correctionSnapshot.collections.front(),secondCorrection},volumeCoordinates("w",1));
        mustFail([&]{replaceAttachedCollections(session,attachment,staleCorrections,{},volumeCoordinates("w",1));});
        require(attachedCollections(session,attachment,surface.uuid,"corrections").collections.size()==2,
                "stale replacement cannot retire an unseen attachment");
        auto mappedCorrections=attachedCollections(session,attachment,surface.uuid,"corrections",ViewFrame{"w2",1});
        session.editCurrent(attachment,{collectionRegistration},[&](const StoreReader& reader,const auto&){
            return std::vector<TransactionOperation>{UpdateObjectOp{objectRecordJson(volumeTransformRecord(
                reader.currentObject(collectionRegistration)->record,"w","w2",VolumeAffine::scale(3),"changed"))}};
        });
        mustFail([&]{replaceAttachedCollections(session,attachment,mappedCorrections,mappedCorrections.collections,volumeCoordinates("w2",1));});
        session.editCurrent(attachment,{collectionRegistration},[&](const StoreReader& reader,const auto&){
            return std::vector<TransactionOperation>{UpdateObjectOp{objectRecordJson(volumeTransformRecord(
                reader.currentObject(collectionRegistration)->record,"w","w2",VolumeAffine::scale(2),"twice"))}};
        });
        correctionSnapshot=attachedCollections(session,attachment,uppercase,"corrections");
        replaceAttachedCollections(session,attachment,correctionSnapshot,{},volumeCoordinates("w",1));
        session.readStore(attachment,[&](const StoreReader& reader,const auto&){
            require(!reader.currentObject(surface.uuid)->record.retired,"removing attachments never retires their owner");
        });
        require(volumeCollections(session,attachment,{"w"}).size()==1,"attached collections are not the volume's");
        // Changing registration must not reinterpret points loaded before it,
        // even though the collection's complete object reference stays unchanged.
        auto loaded=volumeCollections(session,attachment,{"w2"}).front();
        loaded.points.points[0][0]+=1;
        session.editCurrent(attachment,{collectionRegistration},[&](const StoreReader& reader,const auto&){
            return std::vector<TransactionOperation>{UpdateObjectOp{objectRecordJson(volumeTransformRecord(
                reader.currentObject(collectionRegistration)->record,"w","w2",VolumeAffine::scale(3),"changed"))}};
        });
        mustFail([&]{writeVolumeCollections(session,attachment,{"w2"},{loaded},{});});
        auto reloaded=volumeCollections(session,attachment,{"w2"}).front();
        require(reloaded.reference==loaded.reference,"registration change alone preserves collection identity");
        reloaded.points.points[0][0]+=1;
        writeVolumeCollections(session,attachment,{"w2"},{reloaded},{});
        writeVolumeCollections(session,attachment,{"w"},{},{collection.uuid});
        require(volumeCollections(session,attachment,{"w"}).empty(),"a removed collection is retired");
        // At a working level: written and read at a scale of the volume's voxels.
        AttachedCollection coarse=collection;coarse.uuid=vc::objects::util::newUuid();
        writeVolumeCollections(session,attachment,{"w",0.25},{coarse},{});
        const auto full=volumeCollections(session,attachment,{"w"});
        require(full.size()==1&&full[0].points.points[0]==std::array<double,3>{28,32,36},
                "a collection written at a scale is bound at that scale");
        const auto again=volumeCollections(session,attachment,{"w",0.25});
        require(again.size()==1&&again[0].points.points[0]==std::array<double,3>{7,8,9},"and reads back at it");
    }
    // Several numbered object versions can share one geometry payload. Each
    // historical read must use the coordinate metadata of the selected version.
    {
        auto history = ObjectStore::create(directory.path / "surface-history.vcobj", options);
        std::string uuid;
        vc::geometry::Surface grid{1, 2, {1, 1}, {{2, 4, 6}, {8, 10, 12}}};
        {
            auto txn = history.write();
            ObjectRecord record; record.kind = "surface";
            record.meta = R"({"coordinates":{"volume_uuid":"a","scale_factor":1}})";
            uuid = history.upsertObject(txn, record);
            history.putGeometry(txn, uuid, vc::geometry::encode(grid));
            txn.commit();
        }
        {
            auto txn = history.write();
            history.setMeta(txn, uuid, "coordinates", R"({"volume_uuid":"c","scale_factor":2})");
            txn.commit();
        }
        auto check = [&] {
            auto txn = history.read();
            LocalStoreReader reader(history, txn);
            const auto first = readSurfaceGrid(reader, uuid, "a", 1, 1);
            const auto second = readSurfaceGrid(reader, uuid, "c", 1, 2);
            require(first.points == std::vector<float>{2, 4, 6, 8, 10, 12} &&
                    second.points == std::vector<float>{1, 2, 3, 4, 5, 6}, "historical coordinate metadata");
            require(first.scale == std::array<double, 2>{1, 1} && second.scale == std::array<double, 2>{2, 2},
                    "historical grid scale");
            require(first.geometryRevision == second.geometryRevision && first.reference().version == 1 && second.reference().version == 2,
                    "metadata-only versions share geometry");
            require(nlohmann::json::parse(first.record.meta).at("coordinates").at("volume_uuid") == "a",
                    "record and geometry use the same numbered version");
            const auto scaled = readSurfaceGrid(reader, uuid, "a", .5, 1);
            require(scaled.points == second.points, "historical reads respect target scale");
            const auto selected = reader.objectsAtVersions({reader.currentObject(uuid)->reference(1)}).front();
            const auto stored = readSurfaceGrid(reader, *selected);
            require(stored.points == first.points && stored.record.meta == first.record.meta,
                    "stored-coordinate adapters retain the selected metadata too");
        };
        check();
        {
            auto txn = history.write();
            grid.points[0][0] = 20;
            history.putGeometry(txn, uuid, vc::geometry::encode(grid), history.currentGeometry(txn, uuid)->uuid);
            txn.commit();
        }
        check(); // The historical payload is no longer the current geometry.
    }
    // Growing a masked surface through a view must not stamp old invalid cells
    // onto the grown grid or resurrect hidden canonical coordinates.
    {
        auto store = ObjectStore::create(directory.path / "surface-mask-growth.vcobj", options);
        vc::geometry::Surface initial{3, 3, {1, 1}, {}};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) initial.points.push_back({float(c), float(r), 4.f});
        // Row 2 is an invalid/masked border (row 2 col 1 has hidden coords, row 2 col 2 is missing).
        initial.points[2 * 3 + 2] = {-1, -1, -1};
        initial.validity = {255, 255, 255, 255, 255, 255, 0, 0, 0};
        std::string uuid;
        {
            auto txn = store.write();
            ObjectRecord r; r.kind = "surface";
            r.meta = R"({"coordinates":{"volume_uuid":"a","scale_factor":0.5}})";
            uuid = store.upsertObject(txn, r);
            store.putGeometry(txn, uuid, vc::geometry::encode(initial));
            txn.commit();
        }
        GeometrySnapshot snapshot(store);
        const auto view = snapshot.surface(uuid).viewTransformedAt("a");
        // Resized growth with no validity channel (as after invalidateMask()):
        // fills row 2 (previously masked border) and adds row 3; leaves (2, 0) empty.
        vc::geometry::Surface grown{4, 3, {0.5, 0.5}, std::vector<vc::geometry::SurfacePoint>(12, {-1, -1, -1})};
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 3; ++c)
                if (!(r == 2 && c == 0)) grown.points[size_t(r * 3 + c)] = {float(2 * c), float(2 * r), 8.f};
        const auto canonical = view.canonicalSurface(grown);
        require(canonical.validity.empty(), "resized canonical surface without mask drops stale validity");
        require(canonical.valid(2, 1) && canonical.vertex(2, 1) == vc::geometry::SurfacePoint{1, 2, 4},
                "grown vertices inside the old masked border stay valid");
        require(canonical.valid(3, 1) && canonical.vertex(3, 1) == vc::geometry::SurfacePoint{1, 3, 4},
                "grown vertices past the old border stay valid");
        require(!canonical.valid(2, 0) && canonical.vertex(2, 0) == vc::geometry::SurfacePoint{-1, -1, -1},
                "empty vertices on a resized grid do not resurrect hidden masked coordinates");
        // Same-shape canonicalSurface without validity keeps untouched masked vertices
        // and unmasks newly filled ones.
        vc::geometry::Surface filled{3, 3, {0.5, 0.5}, std::vector<vc::geometry::SurfacePoint>(9, {-1, -1, -1})};
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 3; ++c) filled.points[size_t(r * 3 + c)] = {float(2 * c), float(2 * r), 8.f};
        filled.points[2 * 3 + 1] = {2.f, 4.f, 8.f}; // exact same canonical coords as hidden (2, 1)
        const auto canonicalSame = view.canonicalSurface(filled);
        require(!canonicalSame.valid(2, 0) && canonicalSame.vertex(2, 0) == vc::geometry::SurfacePoint{0, 2, 4},
                "untouched masked vertex keeps its hidden canonical coordinates");
        require(canonicalSame.valid(2, 1) && canonicalSame.vertex(2, 1) == vc::geometry::SurfacePoint{1, 2, 4},
                "filling a masked vertex unmasks it");
        // Sparse surfaceEdits also unmasks when the filled coordinates match the hidden ones.
        const auto unmaskEdits = view.surfaceEdits(2, 1, 1, 1, {{2.f, 4.f, 8.f}});
        require(unmaskEdits.size() == 1 && unmaskEdits[0].array == "valid" && unmaskEdits[0].bytes == std::vector<uint8_t>{255},
                "surfaceEdits unmasks a vertex even when its canonical coordinates are unchanged");
    }
    {
        auto masked = ObjectStore::create(directory.path / "masked-grid.vcobj", options);
        auto txn = masked.write(); ObjectRecord record; record.kind = "surface";
        record.meta = R"({"coordinates":{"volume_uuid":"masked-source","scale_factor":1}})";
        VolumeAffine translation;
        translation(0, 3) = 10; translation(1, 3) = -3; translation(2, 3) = 20;
        masked.registerVolumeTransform(txn, "masked-source", "masked-target", translation, "masked grid regression");
        VolumeAffine negative;
        negative(0, 3) = -3; negative(1, 3) = -4; negative(2, 3) = -7;
        masked.registerVolumeTransform(txn, "masked-source", "negative", negative, "masked fill");
        const auto uuid = masked.upsertObject(txn, record);
        vc::geometry::Surface shape{1, 2, {1, 1}, {{2, 4, 6}, {8, 10, 12}}};
        shape.validity = {0, 1};
        masked.putGeometry(txn, uuid, vc::geometry::encode(shape)); txn.commit();
        auto read = masked.read(); LocalStoreReader reader(masked, read);
        const auto selected = *reader.currentObject(uuid);
        const auto visible = readSurfaceGrid(reader, selected);
        const auto editable = readSurfaceGrid(reader, selected, nullptr, false);
        require(visible.points == std::vector<float>{-1,-1,-1,8,10,12} &&
                editable.points == std::vector<float>{2,4,6,8,10,12} && visible.valid == editable.valid,
                "shared surface materialization masks for display but preserves coordinates for editing");
        const auto transformed = GeometrySnapshot(reader).surface(selected).viewTransformedAt("masked-target");
        const auto negativeView = GeometrySnapshot(reader).surface(selected).viewTransformedAt("negative");
        auto filled = shape;
        filled.validity.clear();
        filled.points = {{-1, 0, -1}, {5, 6, 5}};
        const auto saved = negativeView.canonicalSurface(filled);
        require(saved.valid(0, 0) && saved.points[0] == shape.points[0], "negative display fill restores masked vertex");
        const auto edits = negativeView.surfaceEdits(0, 0, 1, 1, {filled.points[0]});
        require(edits.size() == 1 && edits[0].array == "valid" && edits[0].bytes == std::vector<uint8_t>{255},
                "negative display fill needs only the mask edit when hidden coordinates match");
        const auto transformedVisible = readSurfaceGrid(reader, selected, &transformed);
        const auto transformedEditable = readSurfaceGrid(reader, selected, &transformed, false);
        require(transformedVisible.points == std::vector<float>{-1,-1,-1,18,7,32} &&
                transformedEditable.points == std::vector<float>{12,1,26,18,7,32},
                "transformed surface materialization preserves masked coordinates only for editing");
        require(transformedVisible.valid == std::vector<uint8_t>{0,255} &&
                transformedEditable.valid == transformedVisible.valid,
                "retaining transformed masked coordinates does not make the vertex valid");
    }
    std::cout<<"object volume transformation checks passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
