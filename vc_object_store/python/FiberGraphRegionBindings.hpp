#pragma once
#include "vc_object_store/objects/FiberGraphRegion.hpp"
#include <nanobind/ndarray.h>

namespace {
void bindFiberGraphRegion(nb::module_& module)
{
    using namespace nb::literals;
    using Points=nb::ndarray<const double,nb::ndim<3>,nb::c_contig,nb::device::cpu>;
    const auto rows=[](const Points& a,const char* name){
        if(a.shape(1)!=2||a.shape(2)!=3)throw std::invalid_argument(std::string(name)+" must be [M,2,3] float64");
        return std::span(reinterpret_cast<const std::array<double,6>*>(a.data()),a.shape(0));
    };
    module.def("crossing_grid_max",[rows](nb::ndarray<const uint8_t,nb::ndim<3>,nb::c_contig,nb::device::cpu> grid,
            const std::array<double,3>& origin,double cell,Points points,int dilate,size_t workers){
        vo::FiberUint8Grid g{std::span(grid.data(),grid.size()),{int64_t(grid.shape(0)),int64_t(grid.shape(1)),int64_t(grid.shape(2))},origin,cell};
        const auto p=rows(points,"points");
        auto out=std::make_unique<std::vector<uint8_t>>();
        {nb::gil_scoped_release release;*out=vo::crossingGridMax(g,p,dilate,workers);}
        auto* raw=out.release();const size_t m=raw->size();
        nb::capsule owner(raw,[](void* q)noexcept{delete static_cast<std::vector<uint8_t>*>(q);});
        return nb::ndarray<uint8_t,nb::numpy,nb::ndim<1>>(raw->data(),{m},owner);
    },"grid"_a,"origin"_a,"cell"_a,"points"_a,"dilate"_a=0,"workers"_a=32,
      "Per crossing the largest uint8 grid value (grid zyx, cell (0,0,0) at origin xyz, cubic cells) along the segment "
      "between its two points [M,2,3], the grid max-dilated by `dilate` cells first.");
    module.def("write_sign_consensus",[rows](const std::string& prefix,Points points,Points signed_normals,
            nb::ndarray<const double,nb::ndim<1>,nb::c_contig,nb::device::cpu> weights,
            nb::ndarray<const double,nb::ndim<1>,nb::c_contig,nb::device::cpu> scales,
            double cell,double contradiction,int64_t min_crossings){
        vo::FiberSignConsensus r;
        const auto p=rows(points,"points");const auto n=rows(signed_normals,"signed_normals");
        {nb::gil_scoped_release release;
            r=vo::writeSignConsensus(prefix,p,n,std::span(weights.data(),weights.shape(0)),
                                     std::span(scales.data(),scales.shape(0)),cell,contradiction,min_crossings);}
        nb::dict out;out["cells"]=r.cells;out["contradiction_cells"]=r.contradictions;
        out["minority_share_p50"]=r.minorityShareP50;out["minority_share_p90"]=r.minorityShareP90;
        return out;
    },"prefix"_a,"points"_a,"signed_normals"_a,"weights"_a,"scales"_a,"cell"_a=128.,"contradiction"_a=.2,"min_crossings"_a=3,
      "Sign consensus per cubic cell (FiberGraphRegion.hpp): <prefix>_cells.tsv and <prefix>_arrows.obj (+ .mtl).");
}
}
