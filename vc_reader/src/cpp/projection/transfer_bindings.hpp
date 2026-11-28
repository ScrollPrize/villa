#pragma once
#include <cstddef>
#include "transfer.hpp"
#include "mask.hpp"
#include "surface_locate.hpp"
namespace vcr::projection::python {
inline void bind(nb::module_& m){
    m.def("_project_mask",[](geometry::Array positions,geometry::Array normals,geometry::Array mask,geometry::Array valid,std::array<std::int64_t,3> origin,float thickness,geometry::Array output){
        if(positions.ndim()!=3||output.ndim()!=3)throw nb::value_error("expected H,W,3 positions and 3D output");
        int id=geometry::array_device(positions);auto h=positions.shape(0),w=positions.shape(1);
        geometry::check(positions,nb::dtype<float>(),{h,w,3},id);geometry::check(normals,nb::dtype<float>(),{h,w,3},id);
        for(auto a:{mask,valid})geometry::check(a,nb::dtype<bool>(),{h,w},id);
        geometry::check(output,nb::dtype<std::uint32_t>(),{output.shape(0),output.shape(1),output.shape(2)},id);
        geometry::disjoint({positions,normals,mask,valid},{output});MaskBand g;g.rows=int(h);g.cols=int(w);
        g.positions=static_cast<const float*>(positions.data());g.normals=static_cast<const float*>(normals.data());g.mask=static_cast<const bool*>(mask.data());g.valid=static_cast<const bool*>(valid.data());g.halfThickness=thickness;
        for(int a=0;a<3;++a){g.origin[a]=origin[a];g.shape[a]=output.shape(a);}
        nb::gil_scoped_release release;projectMask(g,static_cast<std::uint32_t*>(output.data()),id);
    });
    m.def("_surface_transfer",[](std::vector<geometry::Array> a,std::array<int,2> label,std::array<int,2> output,std::array<int,4> bounds,std::array<float,2> offset,float distance,float seam,geometry::Array indices,geometry::Array valid,geometry::Array distances){
        using geometry::check;using geometry::array_device;
        if(a.size()!=12||a[0].ndim()!=4||a[3].ndim()!=4)throw nb::value_error("invalid surface transfer arrays");
        int id=array_device(a[0]);auto h=a[0].shape(1),w=a[0].shape(2),sh=a[3].shape(1),sw=a[3].shape(2);
        check(a[0],nb::dtype<float>(),{1,h,w,3},id);check(a[1],nb::dtype<bool>(),{1,h,w},id);check(a[2],nb::dtype<float>(),{1,3,h,w,3},id);
        check(a[3],nb::dtype<float>(),{1,sh,sw,3},id);check(a[4],nb::dtype<bool>(),{1,sh,sw},id);
        for(int k:{5,6})check(a[k],nb::dtype<float>(),{h,w},id);check(a[7],nb::dtype<bool>(),{h,w},id);
        for(int k:{8,9,10}){if(a[k].size())check(a[k],nb::dtype<float>(),{h,w},id);}
        if(bool(a[8].size())!=bool(a[9].size())||(a[10].size()&&(!a[8].size()||!std::isfinite(seam)||seam<=0)))throw nb::value_error("invalid seam fields");
        if(a[11].size())check(a[11],nb::dtype<std::uint8_t>(),{std::size_t(label[0]),std::size_t(label[1])},id);
        if(bounds[1]<=bounds[0]||bounds[3]<=bounds[2])throw nb::value_error("empty tile");
        auto th=std::size_t(bounds[1]-bounds[0]),tw=std::size_t(bounds[3]-bounds[2]);
        check(indices,nb::dtype<std::int64_t>(),{th,tw},id);check(valid,nb::dtype<std::uint8_t>(),{th,tw},id);check(distances,nb::dtype<float>(),{th,tw},id);
        for(auto input:a)geometry::disjoint({input},{indices,valid,distances});
        RasterRequest r{};r.target_height=h;r.target_width=w;r.source_height=sh;r.source_width=sw;r.label_height=label[0];r.label_width=label[1];r.output_height=output[0];r.output_width=output[1];
        r.row_start=bounds[0];r.row_end=bounds[1];r.col_start=bounds[2];r.col_end=bounds[3];r.label_offset_y=offset[0];r.label_offset_x=offset[1];r.max_distance=distance;r.max_seam_distance=seam;
        auto f=[&](int k){return static_cast<const float*>(a[k].data());};auto u=[&](int k){return static_cast<const std::uint8_t*>(a[k].data());};
        r.target.xyz=f(0);r.target.valid=static_cast<const bool*>(a[1].data());r.target.du=f(2);r.target.dv=f(2)+h*w*3;r.target.duv=f(2)+h*w*6;
        r.source.xyz=f(3);r.source.valid=static_cast<const bool*>(a[4].data());r.source.triangles=true;
        r.uv_rows=f(5);r.uv_cols=f(6);r.uv_valid=u(7);
        r.fill_seams=bool(a[8].size());r.has_seam_limit=bool(a[10].size());r.has_source_validity=bool(a[11].size());
        r.filled_uv_rows=f(8);r.filled_uv_cols=f(9);r.filled_uv_anchor_distance=f(10);r.source_validity=u(11);
        r.output_source_indices=static_cast<std::int64_t*>(indices.data());r.output_validity=static_cast<std::uint8_t*>(valid.data());r.output_distances=static_cast<float*>(distances.data());
        RasterResult result{};{nb::gil_scoped_release release;transfer(r,result,id);}
        return std::array<std::int64_t,5>{result.target_surface_valid,result.measured_pixels,result.seam_filled_pixels,result.seam_blocked_pixels,result.inherited_filled_pixels};
    });
    m.def("_grid_vertex_query",[](geometry::Array sorted_points,geometry::Array unique_cell_ids,geometry::Array cell_offsets,geometry::Array order,
                                  std::array<double,3> origin,double cell_size,std::array<std::int64_t,3> grid_shape,
                                  geometry::Array queries,std::int64_t k,double max_distance,int workers,
                                  geometry::Array out_distances,geometry::Array out_indices){
        using geometry::check;
        if(sorted_points.ndim()!=2||unique_cell_ids.ndim()!=1||cell_offsets.ndim()!=1||order.ndim()!=1||
           queries.ndim()!=2||out_distances.ndim()!=2||out_indices.ndim()!=2||k<1)
            throw nb::value_error("invalid grid vertex query shapes");
        const auto n=sorted_points.shape(0),u=unique_cell_ids.shape(0),q=queries.shape(0);
        check(sorted_points,nb::dtype<double>(),{n,3},-1);
        check(unique_cell_ids,nb::dtype<std::int64_t>(),{u},-1);
        check(cell_offsets,nb::dtype<std::int64_t>(),{u+1},-1);
        check(order,nb::dtype<std::int64_t>(),{n},-1);
        check(queries,nb::dtype<double>(),{q,3},-1);
        check(out_distances,nb::dtype<double>(),{q,std::size_t(k)},-1);
        check(out_indices,nb::dtype<std::int64_t>(),{q,std::size_t(k)},-1);
        geometry::disjoint({sorted_points,unique_cell_ids,cell_offsets,order,queries},{out_distances,out_indices});
        GridQueryRequest req{};
        req.sorted_points=static_cast<const double*>(sorted_points.data());
        req.unique_cell_ids=static_cast<const std::int64_t*>(unique_cell_ids.data());
        req.cell_offsets=static_cast<const std::int64_t*>(cell_offsets.data());
        req.order=static_cast<const std::int64_t*>(order.data());
        req.queries=static_cast<const double*>(queries.data());
        req.out_distances=static_cast<double*>(out_distances.data());
        req.out_indices=static_cast<std::int64_t*>(out_indices.data());
        req.point_count=std::int64_t(n);
        req.unique_cell_count=std::int64_t(u);
        req.query_count=std::int64_t(q);
        req.k=k;
        for(std::size_t a=0;a<3;++a){req.origin[a]=origin[a];req.grid_shape[a]=grid_shape[a];}
        req.cell_size=cell_size;
        req.max_distance=max_distance;
        req.workers=workers;
        nb::gil_scoped_release release;
        gridVertexQuery(req);
    });
    m.def("_locate_surface_triangles",[](geometry::Array queries,geometry::Array neighbor_indices,geometry::Array valid_flat,
                                         geometry::Array tx,geometry::Array ty,geometry::Array tz,geometry::Array quad_valid,
                                         double max_distance,int workers,
                                         geometry::Array out_row,geometry::Array out_col,geometry::Array out_accepted,geometry::Array out_distance){
        using geometry::check;
        if(queries.ndim()!=2||neighbor_indices.ndim()!=2||valid_flat.ndim()!=1||
           tx.ndim()!=2||ty.ndim()!=2||tz.ndim()!=2||quad_valid.ndim()!=2||
           out_row.ndim()!=1||out_col.ndim()!=1||out_accepted.ndim()!=1||out_distance.ndim()!=1)
            throw nb::value_error("invalid surface locate shapes");
        const auto q=queries.shape(0),k=neighbor_indices.shape(1),v=valid_flat.shape(0),h=tx.shape(0),w=tx.shape(1);
        if(h<2||w<2||k<1)throw nb::value_error("surface must be at least 2x2 and k positive");
        check(queries,nb::dtype<double>(),{q,3},-1);
        check(neighbor_indices,nb::dtype<std::int64_t>(),{q,k},-1);
        check(valid_flat,nb::dtype<std::int64_t>(),{v},-1);
        check(tx,nb::dtype<double>(),{h,w},-1);
        check(ty,nb::dtype<double>(),{h,w},-1);
        check(tz,nb::dtype<double>(),{h,w},-1);
        check(quad_valid,nb::dtype<std::uint8_t>(),{h-1,w-1},-1);
        check(out_row,nb::dtype<double>(),{q},-1);
        check(out_col,nb::dtype<double>(),{q},-1);
        check(out_accepted,nb::dtype<bool>(),{q},-1);
        check(out_distance,nb::dtype<double>(),{q},-1);
        geometry::disjoint({queries,neighbor_indices,valid_flat,tx,ty,tz,quad_valid},{out_row,out_col,out_accepted,out_distance});
        LocateRequest req{};
        req.queries=static_cast<const double*>(queries.data());
        req.neighbor_indices=static_cast<const std::int64_t*>(neighbor_indices.data());
        req.valid_flat=static_cast<const std::int64_t*>(valid_flat.data());
        req.tx=static_cast<const double*>(tx.data());
        req.ty=static_cast<const double*>(ty.data());
        req.tz=static_cast<const double*>(tz.data());
        req.quad_valid=static_cast<const std::uint8_t*>(quad_valid.data());
        req.out_row=static_cast<double*>(out_row.data());
        req.out_col=static_cast<double*>(out_col.data());
        req.out_accepted=static_cast<std::uint8_t*>(out_accepted.data());
        req.out_distance=static_cast<double*>(out_distance.data());
        req.query_count=std::int64_t(q);
        req.k=std::int64_t(k);
        req.valid_count=std::int64_t(v);
        req.source_height=std::int64_t(h);
        req.source_width=std::int64_t(w);
        req.max_distance=max_distance;
        req.workers=workers;
        nb::gil_scoped_release release;
        locateTriangles(req);
    });
    m.def("_jacobi_fill_uv",[](geometry::Array field,geometry::Array fill_mask,int iterations,int workers){
        using geometry::check;
        if(field.ndim()!=2||fill_mask.ndim()!=2)throw nb::value_error("jacobi fill expects 2D arrays");
        const auto h=field.shape(0),w=field.shape(1);
        check(field,nb::dtype<double>(),{h,w},-1);
        if(fill_mask.dtype()==nb::dtype<bool>())check(fill_mask,nb::dtype<bool>(),{h,w},-1);
        else check(fill_mask,nb::dtype<std::uint8_t>(),{h,w},-1);
        geometry::disjoint({fill_mask},{field});
        nb::gil_scoped_release release;
        jacobiFillUv(static_cast<double*>(field.data()),static_cast<const std::uint8_t*>(fill_mask.data()),
                     std::int64_t(h),std::int64_t(w),iterations,workers);
    });
    m.def("_prepare_surface_quads",[](geometry::Array tx,geometry::Array ty,geometry::Array tz,geometry::Array valid,geometry::Array out_quad_valid){
        using geometry::check;
        if(tx.ndim()!=2||ty.ndim()!=2||tz.ndim()!=2||valid.ndim()!=2||out_quad_valid.ndim()!=2||tx.shape(0)<2||tx.shape(1)<2)
            throw nb::value_error("surface must be 2D and at least 2x2");
        const auto h=tx.shape(0),w=tx.shape(1);
        check(tx,nb::dtype<double>(),{h,w},-1);
        check(ty,nb::dtype<double>(),{h,w},-1);
        check(tz,nb::dtype<double>(),{h,w},-1);
        if(valid.dtype()==nb::dtype<bool>())check(valid,nb::dtype<bool>(),{h,w},-1);
        else check(valid,nb::dtype<std::uint8_t>(),{h,w},-1);
        check(out_quad_valid,nb::dtype<std::uint8_t>(),{h-1,w-1},-1);
        geometry::disjoint({tx,ty,tz,valid},{out_quad_valid});
        QuadPrepResult res{};
        {
            nb::gil_scoped_release release;
            res=prepareSurfaceQuads(static_cast<const double*>(tx.data()),static_cast<const double*>(ty.data()),
                                    static_cast<const double*>(tz.data()),static_cast<const std::uint8_t*>(valid.data()),
                                    std::int64_t(h),std::int64_t(w),static_cast<std::uint8_t*>(out_quad_valid.data()));
        }
        return std::pair<std::int64_t,double>{res.valid_quad_count,res.max_tri_edge};
    });
}
}
