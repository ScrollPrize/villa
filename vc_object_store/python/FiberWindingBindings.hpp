#pragma once
#include "vc_object_store/ParallelFor.hpp"
#include "vc_object_store/geometry/FiberWinding.hpp"
#include "vc_object_store/geometry/FiberWindingGraph.hpp"
#include "vc_object_store/geometry/FiberCrossingFilter.hpp"
#include "vc_object_store/geometry/FiberWindingFlow.hpp"
#include "vc_object_store/geometry/FiberCrossingStream.hpp"
#include "vc_object_store/geometry/FiberCrossingExport.hpp"
#include "vc_object_store/geometry/FiberCrossingSampler.hpp"
#include "vc_object_store/geometry/SurfaceWinding.hpp"
#include "FiberUvEventBindings.hpp"
#include <nanobind/stl/array.h>
#include <array>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <chrono>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>

namespace {
using WindingI64=nb::ndarray<const int64_t,nb::ndim<1>,nb::c_contig,nb::device::cpu>;
using WindingF64=nb::ndarray<const double,nb::ndim<1>,nb::c_contig,nb::device::cpu>;
using WindingArc=nb::ndarray<const double,nb::ndim<1>,nb::device::cpu>;
using WindingXYZ=nb::ndarray<const double,nb::ndim<2>,nb::c_contig,nb::device::cpu>;
using WindingIndexView=nb::ndarray<const int64_t,nb::ndim<1>,nb::device::cpu>;
using WindingFlag=nb::ndarray<const bool,nb::ndim<1>,nb::c_contig,nb::device::cpu>;

template<class T>auto windingSpan(const T& value){return std::span(value.data(),value.shape(0));}
template<class T>auto windingColumn(std::vector<T>& value,const nb::capsule& owner){
    return nb::ndarray<const T,nb::numpy,nb::ndim<1>>(value.data(),{value.size()},owner);
}
template<class T>nb::capsule windingOwner(std::unique_ptr<T>& value){
    auto* raw=value.release();return nb::capsule(raw,[](void* pointer)noexcept{delete static_cast<T*>(pointer);});
}
inline vc::geometry::Point windingPoint(WindingXYZ points,size_t i){
    return {points.data()[3*i],points.data()[3*i+1],points.data()[3*i+2]};
}
inline std::vector<vc::geometry::Point> windingAxis(WindingXYZ points){
    if(points.shape(1)!=3)throw std::invalid_argument("expected XYZ columns");
    std::vector<vc::geometry::Point> axis(points.shape(0));
    for(size_t i=0;i<axis.size();++i)axis[i]=windingPoint(points,i);
    return axis;
}

struct PyPackedWindingGeometry {
    WindingI64 offsets;
    WindingArc arcs;
    WindingXYZ xyz;
    WindingI64 turns;
    vc::geometry::PackedFiberGeometry geometry;
    PyPackedWindingGeometry(WindingI64 offsets_,WindingArc arcs_,WindingXYZ xyz_,WindingI64 turns_,WindingXYZ axis,double angle,int handedness)
        :offsets(offsets_),arcs(arcs_),xyz(xyz_),turns(turns_),
         geometry(windingSpan(offsets),arcs.data(),arcs.shape(0),arcs.stride(0),
             std::span(xyz.data(),xyz.shape(0)*xyz.shape(1)),windingSpan(turns),
             vc::geometry::WindingSeam(windingAxis(axis),angle,handedness))
    {if(xyz.shape(1)!=3)throw std::invalid_argument("expected packed XYZ triples");}
};

template<class Label>nb::dict windingTargets(const PyPackedWindingGeometry& self,WindingI64 owners,
    nb::ndarray<const Label,nb::ndim<1>,nb::c_contig,nb::device::cpu> labels,
    WindingI64 a,WindingI64 b,WindingF64 arcA,WindingF64 arcB,nb::object directionObject,size_t workers)
{
    std::optional<WindingF64> directions;
    if(!directionObject.is_none())directions=nb::cast<WindingF64>(directionObject);
    auto values=std::make_unique<vc::geometry::FixedFiberTargetColumns<Label>>();
    {nb::gil_scoped_release release;
        *values=vc::geometry::fixedFiberTargetColumns(self.geometry,windingSpan(owners),windingSpan(labels),
            windingSpan(a),windingSpan(b),windingSpan(arcA),windingSpan(arcB),
            directions?std::span<const double>(directions->data(),directions->shape(0)):std::span<const double>{},workers);}
    auto* raw=values.get();auto owner=windingOwner(values);nb::dict result;
    result["target"]=windingColumn(raw->target,owner);
    if(directions){result["ds_a"]=windingColumn(raw->arcA,owner);result["ds_b"]=windingColumn(raw->arcB,owner);}
    return result;
}

// `count` values of `data` into `out` on `workers` threads: the inputs are often memory-mapped, so the reads overlap.
template<class T>void parallelCopy(std::vector<T>& out,const T* data,size_t count,size_t workers){
    out.resize(count);
    constexpr size_t chunk=size_t(1)<<20;
    vc::objects::parallelFor((count+chunk-1)/chunk,std::max<size_t>(1,workers),[&](size_t c){
        const size_t begin=c*chunk,end=std::min(count,begin+chunk);
        std::copy(data+begin,data+end,out.data()+begin);
    });
}
// A crossing set's columns, copied in parallel (GIL released).
template<class I64,class XYZ,class F32>vc::geometry::FiberCrossingSet copiedCrossingSet(const I64& fiberOffset,const F32& fiberXyz,
    const I64& inner,const I64& outer,const XYZ& anchorInner,const XYZ& anchorOuter,size_t workers){
    vc::geometry::FiberCrossingSet set;
    nb::gil_scoped_release release;
    parallelCopy(set.fiberOffset,fiberOffset.data(),size_t(fiberOffset.shape(0)),workers);
    parallelCopy(set.fiberXyz,fiberXyz.data(),size_t(fiberXyz.shape(0))*3,workers);
    parallelCopy(set.inner,inner.data(),size_t(inner.shape(0)),workers);
    parallelCopy(set.outer,outer.data(),size_t(outer.shape(0)),workers);
    parallelCopy(set.anchorInner,anchorInner.data(),size_t(anchorInner.shape(0))*3,workers);
    parallelCopy(set.anchorOuter,anchorOuter.data(),size_t(anchorOuter.shape(0))*3,workers);
    return set;
}
void bindFiberWinding(nb::module_& module){
    using namespace nb::literals;
    const auto owned=[](auto&& values,std::initializer_list<size_t> shape){
        using T=typename std::decay_t<decltype(values)>::value_type;
        auto held=std::make_unique<std::vector<T>>(std::move(values));T* data=held->data();
        nb::capsule owner(held.release(),[](void* p)noexcept{delete static_cast<std::vector<T>*>(p);});
        return nb::ndarray<nb::numpy,T>(data,shape.size(),shape.begin(),owner);
    };
    {
        using Sampler=vc::geometry::FiberCrossingSampler;
        nb::class_<Sampler>(module,"FiberCrossingSampler",
            "Training samples of fiber crossings streamed from a dinovol embedding "
            "(vc_object_store/geometry/FiberCrossingSampler.hpp).")
            .def("__init__",[](Sampler* self,const std::string& embedding,WindingI64 fiberOffset,
                               nb::ndarray<const float,nb::ndim<2>,nb::c_contig,nb::device::cpu> fiberXyz,
                               WindingI64 inner,WindingI64 outer,WindingXYZ anchorInner,WindingXYZ anchorOuter,
                               double levelScale,double levelOffset,size_t workers,size_t readerThreads,double memoryFraction){
                if(fiberXyz.shape(1)!=3||anchorInner.shape(1)!=3||anchorOuter.shape(1)!=3)
                    throw std::invalid_argument("expected XYZ triples");
                auto set=copiedCrossingSet(fiberOffset,fiberXyz,inner,outer,anchorInner,anchorOuter,workers);
                nb::gil_scoped_release release;
                new(self) Sampler(embedding,std::move(set),levelScale,levelOffset,workers,readerThreads,memoryFraction);
            },"embedding"_a,"fiber_offset"_a,"fiber_xyz"_a,"inner"_a,"outer"_a,"anchor_inner"_a,"anchor_outer"_a,
              "level_scale"_a,"level_offset"_a,"workers"_a=32,"reader_threads"_a=16,"memory_fraction"_a=.5)
            .def("token_crops",[owned](const Sampler& self,WindingI64 crossings,int64_t crop,double sigmaTokens){
                vc::geometry::TokenCropBatch batch;
                {nb::gil_scoped_release release;batch=self.tokenCrops({crossings.data(),crossings.shape(0)},crop,sigmaTokens);}
                const size_t n=crossings.shape(0),cells=size_t(crop*crop*crop),channels=size_t(batch.channels);
                nb::dict out;
                out["tokens"]=owned(std::move(batch.tokens),{n,cells,channels});
                out["scale"]=owned(std::move(batch.scale),{n,cells});
                out["geometry"]=owned(std::move(batch.geometry),{n,cells,6});
                return out;
            },"crossings"_a,"crop"_a=12,"sigma_tokens"_a=1.)
            .def("dense_rays",[owned](const Sampler& self,WindingI64 crossings,int64_t samples,double from,double to){
                vc::geometry::DenseRayBatch batch;
                {nb::gil_scoped_release release;batch=self.denseRays({crossings.data(),crossings.shape(0)},samples,from,to);}
                return owned(std::move(batch.values),{size_t(crossings.shape(0)),size_t(samples),size_t(batch.channels)});
            },"crossings"_a,"samples"_a=48,"from"_a=-.5,"to"_a=1.5)
            .def("__len__",&Sampler::size);
    }
    {
        using Stream=vc::geometry::FiberCrossingStream;
        using Out64=nb::ndarray<int64_t,nb::ndim<1>,nb::c_contig,nb::device::cpu>;
        using OutF=nb::ndarray<float,nb::c_contig,nb::device::cpu>;
        using OutI8=nb::ndarray<int8_t,nb::c_contig,nb::device::cpu>;
        nb::class_<Stream>(module,"FiberCrossingStream",
            "Every crossing of a set once, with its pooled token features or token crops, read from a dinovol "
            "embedding in z slabs into caller buffers (vc_object_store/geometry/FiberCrossingStream.hpp).")
            .def("__init__",[](Stream* self,const std::string& embedding,WindingI64 fiberOffset,
                               nb::ndarray<const float,nb::ndim<2>,nb::c_contig,nb::device::cpu> fiberXyz,
                               WindingI64 inner,WindingI64 outer,WindingXYZ anchorInner,WindingXYZ anchorOuter,
                               WindingI64 crossings,double levelScale,double levelOffset,
                               std::optional<std::vector<std::tuple<std::string,double,double>>> masks,
                               int64_t window,double reach,std::optional<int64_t> crop,double sigmaTokens,
                               size_t workers,size_t readerThreads,size_t slabChunkRows,int cudaDevice){
                if(fiberXyz.shape(1)!=3||anchorInner.shape(1)!=3||anchorOuter.shape(1)!=3)
                    throw std::invalid_argument("expected XYZ triples");
                if(masks.has_value()==crop.has_value())
                    throw std::invalid_argument("give either masks (pools) or crop (token crops)");
                auto set=copiedCrossingSet(fiberOffset,fiberXyz,inner,outer,anchorInner,anchorOuter,workers);
                std::vector<int64_t> streamed;
                {nb::gil_scoped_release release;parallelCopy(streamed,crossings.data(),size_t(crossings.shape(0)),workers);}
                std::variant<vc::geometry::FiberTokenPools,vc::geometry::FiberTokenCrops> features;
                if(masks){
                    vc::geometry::FiberTokenPools pools;pools.window=window;pools.reach=reach;
                    using Kind=vc::geometry::FiberTokenMask::Kind;
                    for(const auto& [kind,sigma,t]:*masks){
                        const Kind k=kind=="inner"?Kind::Inner:kind=="outer"?Kind::Outer:kind=="connector"?Kind::Connector:
                                     kind=="connector_point"?Kind::ConnectorPoint:
                                     throw std::invalid_argument("mask kind must be inner, outer, connector or connector_point");
                        pools.masks.push_back({k,sigma,t});
                    }
                    features=std::move(pools);
                }else features=vc::geometry::FiberTokenCrops{*crop,sigmaTokens};
                vc::geometry::FiberCrossingStreamOptions options;
                options.levelScale=levelScale;options.levelOffset=levelOffset;options.workers=workers;
                options.readerThreads=readerThreads;options.slabChunkRows=slabChunkRows;options.cudaDevice=cudaDevice;
                nb::gil_scoped_release release;
                new(self) Stream(embedding,std::move(set),std::move(streamed),std::move(features),options);
            },"embedding"_a,"fiber_offset"_a,"fiber_xyz"_a,"inner"_a,"outer"_a,"anchor_inner"_a,"anchor_outer"_a,
              "crossings"_a,"level_scale"_a,"level_offset"_a,"masks"_a=nb::none(),"window"_a=32,"reach"_a=4.,
              "crop"_a=nb::none(),"sigma_tokens"_a=1.,"workers"_a=24,"reader_threads"_a=8,"slab_chunk_rows"_a=8,"cuda_device"_a=-1,
              "masks: (kind, sigma in tokens, t) with kind inner, outer, connector or connector_point (at fraction t "
              "from the inner to the outer anchor); or crop (tokens per side) and sigma_tokens. cuda_device: pool on "
              "that GPU (a CUDA build), -1 on the CPU.")
            .def("next_pools",[](Stream& self,Out64 crossing,OutF pools){
                nb::gil_scoped_release release;
                return self.nextPools({crossing.data(),crossing.shape(0)},{pools.data(),pools.size()});
            },"crossing"_a,"pools"_a,"Fills the next crossings' indices and pooled vectors (crossings x masks x channels); "
              "returns their count, 0 at the end.")
            .def("next_crops",[](Stream& self,Out64 crossing,OutI8 tokens,OutF scale,OutF geometry){
                nb::gil_scoped_release release;
                return self.nextCrops({crossing.data(),crossing.shape(0)},{tokens.data(),tokens.size()},
                                      {scale.data(),scale.size()},{geometry.data(),geometry.size()});
            },"crossing"_a,"tokens"_a,"scale"_a,"geometry"_a,"Fills the next crossings' indices, token crops "
              "(crossings x crop^3 x channels), scales and geometry (crossings x crop^3 x 6); returns their count, 0 at the end.")
            .def_prop_ro("channels",&Stream::channels)
            .def("__len__",&Stream::size)
            .def_prop_ro("remaining",&Stream::remaining)
            .def_prop_ro("device_seconds",&Stream::deviceSeconds,"With cuda_device: seconds so far of the producer "
                         "for bricks (slab reads, copies) and for batch geometry, of the device (uploads, kernels, "
                         "downloads), and of the device waiting for the producer.");
    }
    using Seam=vc::geometry::WindingSeam;
    module.def("pack_winding_geometry",[](WindingI64 offsets,WindingXYZ xyz,WindingXYZ axis,
                                         double angle,int handedness,int64_t firstOwner,size_t workers){
        if(xyz.shape(1)!=3)throw std::invalid_argument("expected packed XYZ triples");
        auto values=std::make_unique<vc::geometry::PackedWindingColumns>();
        const Seam seam(windingAxis(axis),angle,handedness);
        {nb::gil_scoped_release release;
            *values=vc::geometry::packWindingGeometry(windingSpan(offsets),
                std::span(xyz.data(),xyz.shape(0)*3),seam,firstOwner,workers);}
        auto* raw=values.get();auto owner=windingOwner(values);nb::dict result;
        result["source"]=windingColumn(raw->source,owner);result["arc"]=windingColumn(raw->arc,owner);
        result["turns"]=windingColumn(raw->turns,owner);return result;
    },"offsets"_a,"xyz"_a,"axis"_a,"angle"_a=-std::numbers::pi/2,"handedness"_a=1,"first_owner"_a=0,"workers"_a=1);
    nb::class_<Seam>(module,"NativeWindingSeam")
        .def("__init__",[](Seam* self,WindingXYZ axis,double angle,int handedness){new(self) Seam(windingAxis(axis),angle,handedness);},
             "axis"_a,"angle"_a=-std::numbers::pi/2,"handedness"_a=1)
        .def_prop_ro("handedness",&Seam::handedness)
        .def("relative",[](const Seam& self,WindingXYZ input,size_t workers){
            if(input.shape(1)!=3)throw std::invalid_argument("expected XYZ columns");
            const auto count=input.shape(0);auto values=std::make_unique<std::vector<double>>(count*2);
            {nb::gil_scoped_release release;
                vc::objects::parallelFor((count+4095)/4096,workers,[&](size_t block){
                    for(size_t i=block*4096;i<std::min(count,(block+1)*4096);++i){
                        const auto relative=self.relative(windingPoint(input,i));(*values)[2*i]=relative[0];(*values)[2*i+1]=relative[1];}
                });}
            auto* raw=values.get();auto owner=windingOwner(values);
            return nb::ndarray<const double,nb::numpy,nb::ndim<2>>(raw->data(),{count,size_t(2)},owner);
        },"points"_a,"workers"_a=32)
        .def("segments",[](const Seam& self,WindingXYZ first,WindingXYZ last,size_t workers){
            const auto count=first.shape(0);
            if(first.shape(1)!=3||last.shape(1)!=3||count!=last.shape(0))throw std::invalid_argument("expected matching XYZ segment arrays");
            auto values=std::make_unique<std::vector<int64_t>>(count);
            {nb::gil_scoped_release release;
                vc::objects::parallelFor((count+4095)/4096,workers,[&](size_t block){
                    for(size_t i=block*4096;i<std::min(count,(block+1)*4096);++i)(*values)[i]=self.transport(windingPoint(first,i),windingPoint(last,i));});}
            auto* raw=values.get();auto owner=windingOwner(values);return windingColumn(*raw,owner);
        },"start"_a,"end"_a,"workers"_a=32);
    nb::class_<PyPackedWindingGeometry>(module,"PackedWindingGeometry",
        "Shared packed measured geometry; input buffers are retained and native operations release the GIL.")
        .def(nb::init<WindingI64,WindingArc,WindingXYZ,WindingI64,WindingXYZ,double,int>(),
             "offsets"_a,"arc"_a,"xyz"_a,"turns"_a,"axis"_a,"angle"_a=-std::numbers::pi/2,"handedness"_a=1)
        .def("geometry_priors",[](const PyPackedWindingGeometry& self,WindingI64 owners,WindingI64 family,double spacing,size_t workers){
            auto values=std::make_unique<vc::geometry::FiberGeometryPriors>();
            {nb::gil_scoped_release release;
                *values=vc::geometry::fiberGeometryPriors(self.geometry,windingSpan(owners),windingSpan(family),spacing,workers);}
            auto* raw=values.get();auto owner=windingOwner(values);nb::dict result;
            result["directions"]=windingColumn(raw->directions,owner);result["phase"]=windingColumn(raw->phase,owner);
            result["z"]=windingColumn(raw->z,owner);result["radii"]=windingColumn(raw->radii,owner);
            result["minimum_turn"]=windingColumn(raw->minimumTurn,owner);result["maximum_turn"]=windingColumn(raw->maximumTurn,owner);
            result["sample_owner"]=windingColumn(raw->sampleOwner,owner);result["sample_arc"]=windingColumn(raw->sampleArc,owner);
            result["sample_phase"]=windingColumn(raw->samplePhase,owner);result["sample_z"]=windingColumn(raw->sampleZ,owner);
            return result;
        },"owners"_a,"family"_a,"spacing"_a=1000.,"workers"_a=32)
        .def("fixed_target_columns",&windingTargets<int64_t>,"owners"_a,"labels"_a.noconvert(),
             "a"_a,"b"_a,"arc_a"_a,"arc_b"_a,"directions"_a=nb::none(),"workers"_a=32)
        .def("fixed_target_columns",&windingTargets<double>,"owners"_a,"labels"_a.noconvert(),
             "a"_a,"b"_a,"arc_a"_a,"arc_b"_a,"directions"_a=nb::none(),"workers"_a=32)
        .def("crossing_sides",[](const PyPackedWindingGeometry& self,WindingI64 a,WindingI64 b,WindingI64 family,
            WindingI64 signs,WindingArc arcA,WindingArc arcB,WindingArc distance,WindingXYZ connector,WindingXYZ normalA,
            WindingXYZ normalB,double offset,size_t workers){
            const size_t n=a.shape(0);
            if(b.shape(0)!=n||arcA.shape(0)!=n||arcB.shape(0)!=n||distance.shape(0)!=n||connector.shape(0)!=n||
               normalA.shape(0)!=n||normalB.shape(0)!=n||connector.shape(1)!=3||normalA.shape(1)!=3||normalB.shape(1)!=3)
                throw std::invalid_argument("crossing_sides columns differ in length");
            std::vector<int64_t> transport(n),plus(n),minus(n);std::vector<int8_t> orderA(n),orderB(n);std::vector<uint8_t> decidable(n);
            {nb::gil_scoped_release release;
                vc::objects::parallelFor((n+65535)/65536,std::max<size_t>(1,workers),[&](size_t task){
                    for(size_t k=task*65536;k<std::min(n,(task+1)*65536);++k){
                        const auto arc=[](const WindingArc& v,size_t i){return v.data()[i*size_t(v.stride(0))];};
                        const auto xyz=[](const WindingXYZ& v,size_t i){return vc::geometry::Point{v.data()[3*i],v.data()[3*i+1],v.data()[3*i+2]};};
                        vc::geometry::WindingEvent e;e.a=a.data()[k];e.b=b.data()[k];
                        e.familyA=family.data()[e.a];e.familyB=family.data()[e.b];e.signA=signs.data()[e.a];e.signB=signs.data()[e.b];
                        e.arcA=arc(arcA,k);e.arcB=arc(arcB,k);e.distance=arc(distance,k);
                        e.connector=xyz(connector,k);e.normalA=xyz(normalA,k);e.normalB=xyz(normalB,k);
                        e.perpendicularOffset=offset;
                        const auto r=vc::geometry::windingCrossingSides(self.geometry,e);
                        transport[k]=r.transport;plus[k]=r.plus;minus[k]=r.minus;orderA[k]=r.orderA;orderB[k]=r.orderB;decidable[k]=r.decidable;
                    }
                });}
            nb::dict out;
            const auto column=[](auto&& values){using T=typename std::decay_t<decltype(values)>::value_type;
                auto* raw=new std::vector<T>(std::move(values));
                nb::capsule owner(raw,[](void* q)noexcept{delete static_cast<std::vector<T>*>(q);});
                return nb::ndarray<T,nb::numpy,nb::ndim<1>>(raw->data(),{raw->size()},owner);};
            out["transport"]=column(std::move(transport));out["plus"]=column(std::move(plus));out["minus"]=column(std::move(minus));
            out["order_a"]=column(std::move(orderA));out["order_b"]=column(std::move(orderB));out["decidable"]=column(std::move(decidable));
            return out;
        },"a"_a,"b"_a,"family"_a,"signs"_a,"arc_a"_a,"arc_b"_a,"distance"_a,"connector"_a,"normal_a"_a,"normal_b"_a,
          "perpendicular_offset"_a=.5,"workers"_a=32,
          "Per raw perpendicular crossing (a, b: catalog indices) each side's own order, the integer steps for either "
          "order and the seam transport (FiberWindingGraph.hpp windingCrossingSides).")
        .def("prepare_winding_graph",[](const PyPackedWindingGeometry& self,WindingIndexView a,WindingIndexView b,
            WindingI64 graphToCatalog,WindingI64 family,WindingI64 signs,WindingArc arcA,WindingArc arcB,
            WindingArc distance,WindingFlag parallel,WindingXYZ normalA,WindingXYZ normalB,WindingXYZ connector,
            WindingFlag validA,WindingFlag validB,WindingFlag validConnector,
            std::optional<nb::ndarray<const uint8_t,nb::ndim<1>,nb::c_contig,nb::device::cpu>> crossingFindings,
            std::optional<WindingF64> crossingAlternative,std::optional<WindingFlag> farther,std::optional<WindingF64> atLeast,
            double scale,double offset,double parallelWeight,double perpendicularWeight,
            double dotWeightPower,bool dampByWindingDistance,double signWeight,bool enclosures,bool eventTargets,
            std::array<double,4> calibration,bool calibrateFartherOnly,double fartherApartFactor,std::optional<WindingF64> stepCostWeights,double stepCostBinWidth,int64_t stepCostBins,int64_t stepCostMin,int64_t stepCostSteps,
            size_t constraintBatch,size_t readBatch,size_t workers,bool progress){
            if(normalA.shape(1)!=3||normalB.shape(1)!=3||connector.shape(1)!=3)
                throw std::invalid_argument("winding graph normals require XYZ triples");
            vc::geometry::FiberWindingGraphInput input{
                {a.data(),a.shape(0),a.stride(0)},{b.data(),b.shape(0),b.stride(0)},
                windingSpan(graphToCatalog),windingSpan(family),windingSpan(signs),
                {arcA.data(),arcA.shape(0),arcA.stride(0)},{arcB.data(),arcB.shape(0),arcB.stride(0)},
                {distance.data(),distance.shape(0),distance.stride(0)},
                windingSpan(parallel),windingSpan(validA),windingSpan(validB),windingSpan(validConnector),
                std::span(normalA.data(),normalA.shape(0)*3),std::span(normalB.data(),normalB.shape(0)*3),
                std::span(connector.data(),connector.shape(0)*3)};
            if(bool(crossingFindings)!=bool(crossingAlternative))
                throw std::invalid_argument("crossing findings and alternatives come together");
            if(crossingFindings){
                input.crossingFindings=std::span(crossingFindings->data(),crossingFindings->shape(0));
                input.crossingAlternative=windingSpan(*crossingAlternative);
            }
            if(farther)input.farther=windingSpan(*farther);
            if(atLeast){
                if(!(signWeight>0))throw std::invalid_argument("at_least needs a sign weight (its bounds are one-sided constraints)");
                input.atLeast=windingSpan(*atLeast);
            }
            vc::geometry::FiberWindingGraphOptions options;
            options.windingScale=scale;options.perpendicularOffset=offset;
            options.perpendicularWeight=perpendicularWeight;options.parallelWeight=parallelWeight;
            options.dotWeightPower=dotWeightPower;options.dampByWindingDistance=dampByWindingDistance;
            options.signWeight=signWeight;options.enclosures=enclosures;
            options.constraintBatch=constraintBatch;options.readBatch=readBatch;options.workers=workers;
            options.eventTargets=eventTargets;
            options.calibrationVOutside={calibration[0],calibration[1]};options.calibrationHOutside={calibration[2],calibration[3]};options.calibrateFartherOnly=calibrateFartherOnly;
            if(!(fartherApartFactor>0)||fartherApartFactor>1)throw std::invalid_argument("farther_apart_factor must be in (0, 1]");
            if(fartherApartFactor<1&&!(signWeight>0))throw std::invalid_argument("farther_apart_factor needs a sign weight");
            options.fartherApartFactor=fartherApartFactor;
            if(stepCostWeights){
                auto table=std::make_shared<vc::geometry::WindingStepCostTable>();
                table->binWidth=stepCostBinWidth;table->bins=stepCostBins;table->stepMin=stepCostMin;table->steps=stepCostSteps;
                table->weights.assign(stepCostWeights->data(),stepCostWeights->data()+stepCostWeights->shape(0));
                if(!(table->binWidth>0)||table->bins<=0||table->steps<=0||table->weights.size()!=size_t(2*table->bins*table->steps))
                    throw std::invalid_argument("inconsistent step cost table");
                options.stepCosts=std::move(table);
            }
            // One line a minute, and the last batch.
            std::mutex gate;const auto started=std::chrono::steady_clock::now();auto next=started+std::chrono::seconds(60);
            if(progress)options.progress=[&](size_t rows,size_t total){
                std::lock_guard lock(gate);const auto now=std::chrono::steady_clock::now();
                if(now<next&&rows<total)return;
                next=now+std::chrono::seconds(60);
                std::clog<<"{\"stage\":\"winding_graph_constraints\",\"rows\":"<<rows<<",\"of\":"<<total
                         <<",\"seconds\":"<<std::chrono::duration<double>(now-started).count()<<"}\n"<<std::flush;
            };
            vc::geometry::FiberWindingL1Columns output;
            {nb::gil_scoped_release release;output=vc::geometry::prepareFiberWindingGraph(self.geometry,input,options);}
            nb::dict result;
            result["a"]=uvOwnedColumn(std::move(output.a),output.arcs);
            result["b"]=uvOwnedColumn(std::move(output.b),output.arcs);
            result["target"]=uvOwnedColumn(std::move(output.target),output.arcs);
            result["weight"]=uvOwnedColumn(std::move(output.weight),output.arcs);
            result["read"]=output.read;result["used"]=output.used;result["expanded"]=output.expanded;
            result["without_distance"]=output.withoutDistance;
            result["crossing_filtered"]=output.crossingFiltered;
            if(signWeight>0){
                // Node order a < b: the step b - a is at least (side +1) or at most (side -1) the target.
                result["sign_a"]=uvOwnedColumn(std::move(output.signA),output.signArcs);
                result["sign_b"]=uvOwnedColumn(std::move(output.signB),output.signArcs);
                result["sign_target"]=uvOwnedColumn(std::move(output.signTarget),output.signArcs);
                result["sign_side"]=uvOwnedColumn(std::move(output.signSide),output.signArcs);
                result["sign_weight"]=uvOwnedColumn(std::move(output.signWeight),output.signArcs);
                result["sign_constraints"]=output.signConstraints;
            }
            if(eventTargets){
                result["event_a"]=uvOwnedColumn(std::move(output.eventA),output.events);
                result["event_b"]=uvOwnedColumn(std::move(output.eventB),output.events);
                result["event_target"]=uvOwnedColumn(std::move(output.eventTarget),output.events);
                result["event_measured"]=uvOwnedColumn(std::move(output.eventMeasured),output.events);
                result["event_distance"]=uvOwnedColumn(std::move(output.eventDistance),output.events);
                result["event_weight"]=uvOwnedColumn(std::move(output.eventWeight),output.events);
                result["event_row"]=uvOwnedColumn(std::move(output.eventRow),output.events);
                result["event_transport"]=uvOwnedColumn(std::move(output.eventTransport),output.events);
                // Flat: xyz on input a, then on input b, per event.
                result["event_anchors"]=uvOwnedColumn(std::move(output.eventAnchors),output.events*6);
                // Input order: the catalog fibers of a and b, their arcs (flat a, b) and signed order (+1: a inside).
                result["event_fiber_a"]=uvOwnedColumn(std::move(output.eventFiberA),output.events);
                result["event_fiber_b"]=uvOwnedColumn(std::move(output.eventFiberB),output.events);
                result["event_arcs"]=uvOwnedColumn(std::move(output.eventArcs),output.events*2);
                result["event_sign"]=uvOwnedColumn(std::move(output.eventSign),output.events);
            }
            if(enclosures){
                result["enclosure_a"]=uvOwnedColumn(std::move(output.enclosureA),output.enclosureArcs);
                result["enclosure_b"]=uvOwnedColumn(std::move(output.enclosureB),output.enclosureArcs);
                result["enclosure_target"]=uvOwnedColumn(std::move(output.enclosureTarget),output.enclosureArcs);
                nb::dict counts;counts["pairs"]=output.enclosurePairs;counts["accepted"]=output.enclosureArcs;
                counts["one_sided"]=output.enclosureOneSided;counts["contradictory"]=output.enclosureContradictory;
                counts["nonunique"]=output.enclosureNonunique;result["enclosure_counts"]=counts;
            }
            return result;
        },"i"_a,"j"_a,"graph_to_catalog"_a,"family"_a,"normal_sign"_a,"arc_a"_a,"arc_b"_a,
          "distance"_a,"parallel"_a,"normal_a"_a,"normal_b"_a,"connector"_a,
          "valid_a"_a,"valid_b"_a,"valid_connector"_a,
          "crossing_findings"_a=nb::none(),"crossing_alternative"_a=nb::none(),"farther"_a=nb::none(),"at_least"_a=nb::none(),
          "lasagna_winding_scale"_a=1.,"perpendicular_offset"_a=.5,"parallel_weight"_a=1.,"perpendicular_weight"_a=1.,
          "dot_weight_power"_a=0.,"damp_by_winding_distance"_a=false,"sign_weight"_a=0.,
          "enclosures"_a=false,"event_targets"_a=false,"calibration"_a=std::array<double,4>{1,0,1,0},"calibrate_farther_only"_a=false,"farther_apart_factor"_a=1.,"step_cost_weights"_a=nb::none(),"step_cost_bin_width"_a=0.,"step_cost_bins"_a=0,"step_cost_min"_a=0,"step_cost_steps"_a=0,"constraint_batch"_a=500000,"read_batch"_a=32768,"workers"_a=32,"progress"_a=false)
        .def("surface_winding_arcs",[](const PyPackedWindingGeometry& self,WindingI64 rows,WindingI64 columns,
            nb::ndarray<const float,nb::ndim<1>,nb::c_contig,nb::device::cpu> points,
            nb::ndarray<const uint8_t,nb::ndim<1>,nb::c_contig,nb::device::cpu> valid,
            WindingI64 fiber,WindingI64 surface,WindingF64 arc,WindingF64 column,WindingF64 row,WindingXYZ hit,
            WindingI64 side,WindingF64 distance,
            WindingI64 first,WindingI64 second,WindingF64 firstColumn,WindingF64 firstRow,
            WindingF64 secondColumn,WindingF64 secondRow,WindingXYZ point,WindingI64 family,
            int64_t surfaceNode,double contactWeight,double overlapWeight,double verticalOffset,bool damp){
            // Surfaces as one packed grid column: surface s has rows[s] x columns[s] vertices.
            const size_t surfaces=rows.shape(0),contacts=fiber.shape(0),overlaps=first.shape(0);
            if(columns.shape(0)!=surfaces)throw std::invalid_argument("surface rows and columns differ in length");
            for(const size_t n:{surface.shape(0),arc.shape(0),column.shape(0),row.shape(0),hit.shape(0),side.shape(0),distance.shape(0)})
                if(n!=contacts)throw std::invalid_argument("surface contact columns differ in length");
            for(const size_t n:{second.shape(0),firstColumn.shape(0),firstRow.shape(0),secondColumn.shape(0),secondRow.shape(0),point.shape(0)})
                if(n!=overlaps)throw std::invalid_argument("surface overlap columns differ in length");
            if(hit.shape(1)!=3||point.shape(1)!=3)throw std::invalid_argument("expected XYZ columns");
            auto values=std::make_unique<vc::geometry::SurfaceArcs>();
            int64_t validVertices=0,reachedVertices=0;
            {nb::gil_scoped_release release;
                std::vector<vc::geometry::SurfaceTurns> turns(surfaces);
                size_t vertex=0;
                for(size_t s=0;s<surfaces;++s){
                    const auto count=size_t(rows.data()[s]*columns.data()[s]);
                    if(vertex+count>valid.shape(0)||3*(vertex+count)>points.shape(0))
                        throw std::invalid_argument("surface grids are shorter than their rows and columns state");
                    turns[s]=vc::geometry::surfaceGridTurns(rows.data()[s],columns.data()[s],
                        std::span(points.data()+3*vertex,3*count),std::span(valid.data()+vertex,count),self.geometry.seam());
                    vertex+=count;
                }
                if(vertex!=valid.shape(0)||3*vertex!=points.shape(0))
                    throw std::invalid_argument("surface grids are longer than their rows and columns state");
                std::vector<vc::geometry::SurfaceContact> contactRows(contacts);
                for(size_t i=0;i<contacts;++i)
                    contactRows[i]={fiber.data()[i],surface.data()[i],arc.data()[i],column.data()[i],row.data()[i],
                                    windingPoint(hit,i),int(side.data()[i]),distance.data()[i]};
                std::vector<vc::geometry::SurfaceOverlapPoint> overlapRows(overlaps);
                for(size_t i=0;i<overlaps;++i)
                    overlapRows[i]={first.data()[i],second.data()[i],firstColumn.data()[i],firstRow.data()[i],
                                    secondColumn.data()[i],secondRow.data()[i],windingPoint(point,i)};
                vc::geometry::SurfaceContactOptions options;
                options.verticalOffset=verticalOffset;options.weight=contactWeight;options.dampByWindingDistance=damp;
                *values=vc::geometry::surfaceWindingArcs(self.geometry,turns,contactRows,overlapRows,surfaceNode,
                                                         windingSpan(family),options,overlapWeight);
                for(const auto& t:turns){validVertices+=t.validVertices;reachedVertices+=t.reachedVertices;}
            }
            auto* raw=values.get();auto owner=windingOwner(values);nb::dict result;
            result["a"]=windingColumn(raw->a,owner);result["b"]=windingColumn(raw->b,owner);
            result["target"]=windingColumn(raw->target,owner);result["weight"]=windingColumn(raw->weight,owner);
            result["pair_fiber"]=windingColumn(raw->pairFiber,owner);result["pair_surface"]=windingColumn(raw->pairSurface,owner);
            result["pair_samples"]=windingColumn(raw->pairSamples,owner);result["pair_target"]=windingColumn(raw->pairTarget,owner);
            nb::dict counts;
            counts["contacts"]=raw->contacts;counts["contacts_without_turn"]=raw->contactsWithoutTurn;counts["pairs"]=raw->pairs;
            counts["overlap_points"]=raw->overlapPoints;counts["overlap_points_without_turn"]=raw->overlapPointsWithoutTurn;
            counts["overlap_pairs"]=raw->overlapPairs;counts["overlap_pairs_disagreeing"]=raw->overlapPairsDisagreeing;
            counts["valid_vertices"]=validVertices;counts["reached_vertices"]=reachedVertices;
            result["counts"]=counts;
            return result;
        },"rows"_a,"columns"_a,"points"_a,"valid"_a,"fiber"_a,"surface"_a,"arc"_a,"column"_a,"row"_a,"hit"_a,"side"_a,
          "distance"_a,"first"_a,"second"_a,"first_column"_a,"first_row"_a,"second_column"_a,"second_row"_a,"point"_a,"family"_a,
          "surface_node"_a,"contact_weight"_a=1.,"overlap_weight"_a=1.,"vertical_offset"_a=.5,"damp_by_winding_distance"_a=false,
          "Arcs from fibers to surfaces (nodes surface_node + index) and between overlapping surfaces "
          "(geometry/SurfaceWinding.hpp); surfaces are packed grids, rows[s] x columns[s] vertices each.");
    module.def("fiber_crossing_use",[](nb::ndarray<const uint8_t,nb::ndim<1>,nb::c_contig,nb::device::cpu> findings,
                                       WindingF64 alternative,WindingF64 dot,WindingI64 signProduct,int unsignedDrop){
        const size_t n=findings.shape(0);
        if(alternative.shape(0)!=n||dot.shape(0)!=n||signProduct.shape(0)!=n||unsignedDrop<0||unsignedDrop>255)
            throw std::invalid_argument("invalid crossing use arrays");
        auto used=std::make_unique_for_overwrite<uint8_t[]>(n);auto replaced=std::make_unique_for_overwrite<uint8_t[]>(n);
        auto value=std::make_unique_for_overwrite<double[]>(n);
        for(size_t i=0;i<n;++i){
            const auto use=vc::geometry::fiberCrossingUse(findings(i),alternative(i),dot(i),int(signProduct(i)),uint8_t(unsignedDrop));
            used[i]=use.used;replaced[i]=use.replaced;value[i]=use.dot;
        }
        nb::dict result;
        result["used"]=uvOwnedColumn(std::move(used),n);result["replaced"]=uvOwnedColumn(std::move(replaced),n);
        result["dot"]=uvOwnedColumn(std::move(value),n);
        return result;
    },"findings"_a,"alternative"_a,"dot"_a,"sign_product"_a,"unsigned_drop"_a=int(vc::geometry::kCrossingFirstPassDrop),
      "The shared rule for a measured crossing and its normal-surface findings (geometry/FiberCrossingFilter.hpp): "
      "whether it takes part, the dot to use, and whether that dot is another crossing's. sign_product 0: no signs yet.");
    {
        nb::dict bits;
        bits["matched"]=int(vc::geometry::crossing_finding::Matched);bits["multiple"]=int(vc::geometry::crossing_finding::Multiple);
        bits["nothing_left"]=int(vc::geometry::crossing_finding::NothingLeft);bits["mixed"]=int(vc::geometry::crossing_finding::Mixed);
        bits["mixed_near"]=int(vc::geometry::crossing_finding::MixedNear);bits["several_left"]=int(vc::geometry::crossing_finding::SeveralLeft);
        module.attr("CROSSING_FINDINGS")=bits;
    }
    module.def("fiber_signed_order",[](WindingXYZ connector,WindingXYZ a,WindingXYZ b,double minimum,size_t workers){
        const size_t n=connector.shape(0);
        if(connector.shape(1)!=3||a.shape(1)!=3||b.shape(1)!=3||a.shape(0)!=n||b.shape(0)!=n||!std::isfinite(minimum))
            throw std::invalid_argument("invalid fiber signed-order arrays");
        auto output=std::make_unique_for_overwrite<float[]>(n);
        {nb::gil_scoped_release release;
            vc::objects::parallelFor((n+4095)/4096,workers,[&](size_t block){
                for(size_t i=block*4096;i<std::min(n,(block+1)*4096);++i)
                    output[i]=vc::geometry::fiberSignedOrder(windingPoint(connector,i),windingPoint(a,i),windingPoint(b,i),minimum);
            });}
        return uvOwnedColumn(std::move(output),n);
    },"connector"_a,"inward_a"_a,"inward_b"_a,"cosine_min"_a=.1,"workers"_a=1);
    module.def("fiber_crossing_export",[](WindingI64 row,WindingI64 fiberA,WindingI64 fiberB,WindingI64 transport,
            WindingF64 arcs,WindingF64 anchors,WindingF64 distance,nb::ndarray<const int8_t,nb::ndim<1>,nb::c_contig,nb::device::cpu> sign,
            WindingI64 family,std::optional<WindingI64> winding,std::optional<WindingFlag> main,
            WindingI64 offset,WindingXYZ xyz,WindingF64 arc,bool parallel,size_t workers){
        if(xyz.shape(1)!=3)throw std::invalid_argument("expected packed XYZ triples");
        vc::geometry::FiberCrossingExportInput input{windingSpan(row),windingSpan(fiberA),windingSpan(fiberB),
            windingSpan(transport),windingSpan(arcs),windingSpan(anchors),windingSpan(distance),
            std::span(sign.data(),sign.shape(0)),windingSpan(family),{},{},windingSpan(offset),
            std::span(xyz.data(),xyz.shape(0)*3),windingSpan(arc)};
        if(winding)input.winding=windingSpan(*winding);
        if(main)input.main=windingSpan(*main);
        auto values=std::make_unique<vc::geometry::FiberCrossingExport>();
        {nb::gil_scoped_release release;*values=vc::geometry::fiberCrossingExport(input,parallel,workers);}
        auto* raw=values.get();auto owner=windingOwner(values);nb::dict result;
        const size_t m=raw->row.size(),points=raw->fiberArc.size();
        result["row"]=windingColumn(raw->row,owner);result["inner"]=windingColumn(raw->inner,owner);
        result["outer"]=windingColumn(raw->outer,owner);result["head"]=windingColumn(raw->head,owner);
        if(winding){result["label"]=windingColumn(raw->label,owner);result["separation"]=windingColumn(raw->separation,owner);}
        result["arc_inner"]=windingColumn(raw->arcInner,owner);result["arc_outer"]=windingColumn(raw->arcOuter,owner);
        result["anchor_inner"]=nb::ndarray<const double,nb::numpy,nb::ndim<2>>(raw->anchorInner.data(),{m,size_t(3)},owner);
        result["anchor_outer"]=nb::ndarray<const double,nb::numpy,nb::ndim<2>>(raw->anchorOuter.data(),{m,size_t(3)},owner);
        result["measured_separation"]=windingColumn(raw->measuredSeparation,owner);
        result["fibers"]=windingColumn(raw->fibers,owner);result["fiber_offset"]=windingColumn(raw->fiberOffset,owner);
        result["fiber_xyz"]=nb::ndarray<const float,nb::numpy,nb::ndim<2>>(raw->fiberXyz.data(),{points,size_t(3)},owner);
        result["fiber_arc"]=windingColumn(raw->fiberArc,owner);
        return result;
    },"row"_a,"fiber_a"_a,"fiber_b"_a,"transport"_a,"arcs"_a,"anchors"_a,"distance"_a,"sign"_a,"family"_a,
      "winding"_a=nb::none(),"main"_a=nb::none(),"offset"_a,"xyz"_a,"arc"_a,"parallel"_a,"workers"_a=32,
      "The winding classifier's crossing set from the winding graph's events (geometry/FiberCrossingExport.hpp): "
      "inner fiber first by `winding` (per catalog fiber, with `main` its largest component) or by the events' signed "
      "order, fibers as positions in the returned fiber table (`fibers`: catalog index per entry).");
    module.def("winding_min_cost_flow_available",&vc::geometry::windingMinCostFlowAvailable,
        "True when the native library was built with LEMON (VC_OBJECT_STORE_WITH_LEMON).");
    module.def("solve_winding_min_cost_flow",[](int64_t nodes,WindingI64 a,WindingI64 b,WindingI64 target,WindingF64 weight,
                                                 const std::string& backend,int64_t capacityScale,
                                                 std::optional<WindingI64> side){
        vc::geometry::WindingFlowOptions options;
        options.backend=vc::geometry::parseWindingFlowBackend(backend);options.capacityScale=capacityScale;
        vc::geometry::WindingFlowResult output;
        // `side` per arc: 0 an equation, +1 the step is at least the target, -1 at most.
        std::vector<int> sides;
        if(side){sides.reserve(side->shape(0));for(size_t i=0;i<side->shape(0);++i)sides.push_back(int((*side)(i)));}
        {nb::gil_scoped_release release;
            output=side?vc::geometry::solveWindingMinCostFlow(nodes,windingSpan(a),windingSpan(b),windingSpan(target),windingSpan(weight),
                                                              std::span<const int>(sides),options)
                       :vc::geometry::solveWindingMinCostFlow(nodes,windingSpan(a),windingSpan(b),windingSpan(target),windingSpan(weight),options);}
        nb::dict result;
        result["winding"]=uvOwnedColumn(std::move(output.winding),output.nodes);
        result["flow"]=uvOwnedColumn(std::move(output.flow),output.arcs);
        result["capacity"]=uvOwnedColumn(std::move(output.capacity),output.arcs);
        nb::dict quantization;const auto& q=output.quantization;
        quantization["scale"]=q.scale;quantization["original_arcs"]=q.originalArcs;quantization["retained_arcs"]=q.retainedArcs;
        quantization["dropped_arcs"]=q.droppedArcs;quantization["original_weight"]=q.originalWeight;
        quantization["dropped_original_weight"]=q.droppedWeight;quantization["capacity_absolute_error"]=q.capacityAbsoluteError;
        result["quantization"]=quantization;
        result["backend"]=vc::geometry::windingFlowBackendName(options.backend);
        result["quantized_objective"]=output.quantizedObjective;result["objective"]=output.objective;
        nb::dict timing;timing["graph"]=output.graphSeconds;timing["solve"]=output.solveSeconds;timing["total"]=output.totalSeconds;
        result["timing"]=timing;
        return result;
    },"nodes"_a,"a"_a,"b"_a,"target"_a,"weight"_a,"backend"_a="network_simplex","capacity_scale"_a=1000,
      "side"_a=nb::none(),
      "Exact integer winding assignment of an aggregated L1 arc list via a LEMON min-cost circulation (CPU, small graphs).");
    module.def("winding_grouped_medians",[](WindingI64 groups,WindingF64 input,size_t workers){
        auto values=std::make_unique<vc::geometry::GroupedMedians>();
        {nb::gil_scoped_release release;*values=vc::geometry::groupedMedians(windingSpan(groups),windingSpan(input),workers);}
        auto* raw=values.get();auto owner=windingOwner(values);nb::dict result;
        result["groups"]=windingColumn(raw->groups,owner);result["medians"]=windingColumn(raw->medians,owner);return result;
    },"groups"_a,"values"_a,"workers"_a=32);
}
}
