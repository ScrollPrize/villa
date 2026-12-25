#pragma once
#include "../ops/ringing_overshoot.hpp"
#include "../shared/voxel_transform.hpp"
namespace vcr::transforms {
inline ChannelPlan channel_parameters(const RingingOvershoot& t,const Array& a,Random& r){
    volume_detail::require_image(a);double cutoff=draw(t.cutoff,r);int radius=draw_integer(t.radius,r);
    require(cutoff>0 && cutoff<=1 && radius>=1 && radius<=64,"cutoff must be (0,1], radius [1,64]");ChannelPlan p;p.values={cutoff,double(radius)};return p;
}
template<class T> inline std::vector<T> ringing_weights(double cutoff,int radius){
    std::vector<T> weights(2*radius+1);double total=0;
    for(int j=-radius;j<=radius;++j){
        double weight=j?std::sin(volume_detail::pi*cutoff*j)/(volume_detail::pi*j):cutoff;
        weight*=.5+.5*std::cos(volume_detail::pi*j/(radius+1));
        total+=weights[j+radius]=T(weight);
    }
    // Normalize the short kernel once; the image passes only accumulate taps.
    for(auto& weight:weights) weight=T(double(weight)/total);
    return weights;
}
template<int D,class T> inline void ringing_channel(std::vector<T>& v,const Grid& g,const ChannelPlan& p){
    const double cutoff=p.values[0];const int radius=int(p.values[1]);
    if(cutoff==1)return;
    const auto weights=ringing_weights<T>(cutoff,radius);
    std::vector<T> output(v.size());
    for(int a=0;a<D;++a){
        convolve_axis(v,output,g,a,weights,Boundary::Nearest);
        v.swap(output);
    }
}
template<class T> inline void channel_apply(const RingingOvershoot&,std::vector<T>& v,const Grid& g,const ChannelPlan& p){
    if(g.shape.size()==3) ringing_channel<3>(v,g,p); else ringing_channel<2>(v,g,p);
}
inline void apply(const RingingOvershoot& t,Sample& s,const Parameters& p) { volume_detail::apply_checked_channels(t,s,p); }
} // namespace vcr::transforms
