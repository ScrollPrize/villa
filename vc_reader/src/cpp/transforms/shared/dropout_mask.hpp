#pragma once
#include "../ops/options.hpp"
#include "foreground_selection.hpp"
namespace vcr::transforms::volume_detail {
inline Parameters select_dropout_channels(const ChannelOptions& options,const Sample& s,Random& r) {
    auto p=sample_channels(s,options,r,[&](const Array&,Random&){return ChannelPlan{};});p.shape=sample_shape(s);require(p.shape.size()==2 || p.shape.size()==3,"dropout requires 2D or 3D images");return p;
}
// Sets channels [first,last) of a to value wherever field is nonzero. An array with no voxel
// to erase is left untouched: it is not copied and the value is not converted to its dtype.
inline void erase_channels(Array& a,std::size_t first,std::size_t last,const float* field,double value) {
    const auto n=product(a.spatial());const auto start=std::size_t(std::find_if(field,field+n,[](float v){return v!=0;})-field);
    if(start==n || first==last)return;
    a.data();a.typed([&](const auto* data){using T=std::remove_cv_t<std::remove_pointer_t<decltype(data)>>;const T fill=Array::checked_cast<T>(value);
        for(auto c=first;c<last;++c){T* __restrict out=const_cast<T*>(data)+c*n;for(auto i=start;i<n;++i)out[i]=field[i]!=0?fill:out[i];}});
}
inline void erase_mask(Sample& s,const Parameters& p,const EraseValues& fill) {
    for(const auto& c:p.channels)erase_channels(s.at(c.key).array,c.channel,c.channel+1,p.field.data(),fill.image);
    if(fill.labels)for(auto& [name,f]:s)if(f.target.role==Role::Label)erase_channels(f.array,0,f.array.shape[0],p.field.data(),fill.label);
    restore_valid(s);
}
struct PeriodicHoles {
    std::size_t size[3],offset[3];bool enabled[3];double ratio;
    PeriodicHoles(const Shape& unit_size,const std::string& axes,double ratio,std::uint64_t seed,std::size_t dim):ratio(ratio) {
        const auto sizes=spatial_sizes(unit_size,dim,8);const auto names=vcr::transforms::axes(dim);
        const auto selected=axes.empty()?names:axes;
        require(selected.find_first_not_of(names)==std::string::npos,"axis is not present in the sample");probability(ratio);
        for(std::size_t a=0;a<dim;++a){require(sizes[a]>0 && sizes[a]<=65536,"unit sizes must be [1,65536]");size[a]=sizes[a];offset[a]=std::size_t(uniform(seed,a)*size[a]);enabled[a]=selected.find(names[a])!=std::string::npos;}
    }
    template<int D> VCR_HD bool hole(const GridND<D>& g,std::size_t i,int a) const {return (g.coord(i,a)+offset[a])%size[a]<std::size_t(floor(ratio*size[a]));}
    // hole() along axis a for coordinates [0,n); a disabled axis is all `fallback`.
    std::vector<std::uint8_t> axis_mask(std::size_t a,std::size_t n,bool fallback) const {
        std::vector<std::uint8_t> m(n,fallback);if(enabled[a]){const auto width=std::size_t(floor(ratio*size[a]));for(std::size_t x=0;x<n;++x)m[x]=(x+offset[a])%size[a]<width;}return m;
    }
};
// Field of a separable hole pattern: a voxel is dropped when it is in a hole along every enabled
// axis (any=false, GridDropout) or along at least one (any=true, StripeMasking). Each row is then
// either constant or the x pattern, so the field is appended a row at a time (each element is
// written once, without first zero-filling the whole field).
inline void periodic_field(const PeriodicHoles& h,const Shape& shape,bool any,std::vector<float>& field) {
    const auto dim=shape.size();const std::size_t nz=dim==3?shape[0]:1,ny=shape[dim-2],nx=shape[dim-1];
    const auto mz=dim==3?h.axis_mask(0,nz,!any):std::vector<std::uint8_t>(1,!any),my=h.axis_mask(dim-2,ny,!any),mx=h.axis_mask(dim-1,nx,!any);
    const std::vector<float> row(mx.begin(),mx.end());field.clear();field.reserve(nz*ny*nx);
    for(std::size_t z=0;z<nz;++z)for(std::size_t y=0;y<ny;++y){
        const bool yz=any?mz[z] || my[y]:mz[z] && my[y];
        if(yz==any)field.insert(field.end(),nx,float(any));else field.insert(field.end(),row.begin(),row.end());
    }
}
} // namespace vcr::transforms::volume_detail
