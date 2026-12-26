#pragma once
// Surfaces (tifxyz patches) as winding nodes next to fibers.
//
// A surface is one sheet: every point of it has the surface's winding plus its
// own turn count, the seam crossings along the surface from the surface's
// reference vertex (the valid vertex nearest the grid centre). A fiber point
// and a surface point a measured winding distance apart state the step from the
// fiber's node to the surface's; two overlapping surfaces state the step
// between their nodes by the turns of one shared point.
#include "vc_object_store/geometry/FiberWinding.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace vc::geometry {

// Turn of every vertex of one surface grid relative to its reference vertex.
// Vertices outside the reference vertex's 4-connected component are not
// reached and carry no turn.
struct SurfaceTurns {
    int64_t rows=0,columns=0;
    std::vector<float> points;      // row-major xyz, volume voxels
    std::vector<uint8_t> reached;
    std::vector<int64_t> turn;
    int64_t validVertices=0,reachedVertices=0;
    Point vertex(int64_t row,int64_t column)const{
        const auto i=size_t(row*columns+column);
        return {double(points[3*i]),double(points[3*i+1]),double(points[3*i+2])};
    }
    bool isReached(int64_t row,int64_t column)const{
        return row>=0&&column>=0&&row<rows&&column<columns&&reached[size_t(row*columns+column)];
    }
};

inline SurfaceTurns surfaceGridTurns(int64_t rows,int64_t columns,std::span<const float> points,
                                     std::span<const uint8_t> valid,const WindingSeam& seam)
{
    if(rows<0||columns<0||points.size()!=size_t(rows*columns*3)||valid.size()!=size_t(rows*columns))
        throw std::invalid_argument("surface grid columns have inconsistent sizes");
    SurfaceTurns out;
    out.rows=rows;out.columns=columns;out.points.assign(points.begin(),points.end());
    out.reached.assign(size_t(rows*columns),0);out.turn.assign(size_t(rows*columns),0);
    int64_t reference=-1;double best=std::numeric_limits<double>::infinity();
    const double centreRow=(double(rows)-1)/2,centreColumn=(double(columns)-1)/2;
    for(int64_t r=0;r<rows;++r)for(int64_t c=0;c<columns;++c){
        if(!valid[size_t(r*columns+c)])continue;
        ++out.validVertices;
        const double d=(double(r)-centreRow)*(double(r)-centreRow)+(double(c)-centreColumn)*(double(c)-centreColumn);
        if(d<best){best=d;reference=r*columns+c;}
    }
    if(reference<0)return out;
    std::deque<int64_t> queue{reference};
    out.reached[size_t(reference)]=1;
    while(!queue.empty()){
        const auto at=queue.front();queue.pop_front();
        const int64_t r=at/columns,c=at%columns;
        const auto from=out.vertex(r,c);
        for(const auto [dr,dc]:{std::pair{-1,0},std::pair{1,0},std::pair{0,-1},std::pair{0,1}}){
            const int64_t nr=r+dr,nc=c+dc;
            if(nr<0||nc<0||nr>=rows||nc>=columns)continue;
            const auto next=nr*columns+nc;
            if(!valid[size_t(next)]||out.reached[size_t(next)])continue;
            out.turn[size_t(next)]=out.turn[size_t(at)]+seam.transport(from,out.vertex(nr,nc));
            out.reached[size_t(next)]=1;
            queue.push_back(next);
        }
    }
    out.reachedVertices=std::count(out.reached.begin(),out.reached.end(),uint8_t(1));
    return out;
}

// The turn of a point on a surface at grid position (column, row): the
// nearest reached corner of its cell plus the seam crossings from that corner
// to the point. Empty when no corner of the cell is reached.
inline std::optional<int64_t> surfaceTurnAt(const SurfaceTurns& surface,double column,double row,const Point& point,
                                            const WindingSeam& seam)
{
    const auto c0=int64_t(std::floor(column)),r0=int64_t(std::floor(row));
    std::optional<int64_t> best;double nearest=std::numeric_limits<double>::infinity();
    for(int64_t r=r0;r<=r0+1;++r)for(int64_t c=c0;c<=c0+1;++c){
        if(!surface.isReached(r,c))continue;
        const double d=(double(r)-row)*(double(r)-row)+(double(c)-column)*(double(c)-column);
        if(d<nearest){
            nearest=d;
            best=surface.turn[size_t(r*surface.columns+c)]+seam.transport(surface.vertex(r,c),point);
        }
    }
    return best;
}

// One sample of a fiber in front of or behind a surface: the fiber's node and
// arc, the surface hit (grid position and point), the side (+1: the surface
// lies outward of the fiber, -1: inward) and the measured winding distance.
struct SurfaceContact {
    int64_t fiber=0,surface=0;
    double arc=0,column=0,row=0;
    Point hit{};
    int side=0;
    double distance=0;
};
// One point two overlapping surfaces share, with its grid position on both.
struct SurfaceOverlapPoint {
    int64_t first=0,second=0;
    double firstColumn=0,firstRow=0,secondColumn=0,secondRow=0;
    Point point{};
};

struct SurfaceArcs {
    std::vector<int64_t> a,b,target;
    std::vector<double> weight;
    // Per contact pair: the median of the samples' fractional targets, so a
    // readout can score a solve against what the samples state.
    std::vector<int64_t> pairFiber,pairSurface,pairSamples;
    std::vector<double> pairTarget;
    int64_t contacts=0,contactsWithoutTurn=0,pairs=0,overlapPoints=0,overlapPointsWithoutTurn=0,overlapPairs=0,
            overlapPairsDisagreeing=0;
};

// How fiber/surface contacts are read and weighed.
struct SurfaceContactOptions {
    // A surface lies on the H layer of its sheet: a V fiber lies this many
    // windings outward of its sheet's H layer (the crossings' perpendicular
    // offset), so a contact from a V fiber states one more of it.
    double verticalOffset=.5;
    // The weight of a pair, times min(1, 1/d^2) of the median measured
    // distance d when set (the crossings' inverse-square damping).
    double weight=1;
    bool dampByWindingDistance=false;
};

// Arcs from fibers (nodes 0..) to surfaces (node surfaceNode + surface index)
// and between overlapping surfaces. `family` holds every fiber node's family
// (0 H, 1 V).
//
// Each contact states W_surface - W_fiber = side * distance + (seam crossings
// from the fiber point to the hit) + fiber turn at the arc - surface turn at
// the hit, plus the vertical offset for a V fiber. All contacts of one
// fiber/surface pair are one relation: the median of their values, expanded
// into the two neighbouring integers by its fraction as the crossings' targets
// are, with the pair's weight in total. Each pair of
// overlapping surfaces is one equation W_second - W_first = turn_first -
// turn_second at their shared points (the median over the points; a pair whose
// points disagree is counted), with `overlapWeight`.
inline SurfaceArcs surfaceWindingArcs(const PackedFiberGeometry& geometry,std::span<const SurfaceTurns> surfaces,
    std::span<const SurfaceContact> contacts,std::span<const SurfaceOverlapPoint> overlaps,int64_t surfaceNode,
    std::span<const int64_t> family,const SurfaceContactOptions& options,double overlapWeight)
{
    const auto& seam=geometry.seam();
    SurfaceArcs out;
    const auto checkSurface=[&](int64_t s){
        if(s<0||size_t(s)>=surfaces.size())throw std::invalid_argument("surface index outside the surfaces given");
    };
    std::map<std::pair<int64_t,int64_t>,std::pair<std::vector<double>,std::vector<double>>> pairs;
    for(const auto& contact:contacts){
        checkSurface(contact.surface);
        ++out.contacts;
        if(contact.side!=1&&contact.side!=-1)throw std::invalid_argument("surface contact side must be +1 or -1");
        if(!std::isfinite(contact.distance)||contact.distance<0)throw std::invalid_argument("invalid surface contact distance");
        const auto& surface=surfaces[size_t(contact.surface)];
        const auto turn=surfaceTurnAt(surface,contact.column,contact.row,contact.hit,seam);
        if(!turn){++out.contactsWithoutTurn;continue;}
        if(contact.fiber<0||size_t(contact.fiber)>=family.size())throw std::invalid_argument("surface contact fiber outside the families given");
        const double arc=std::clamp(contact.arc,0.,geometry.arcLength(contact.fiber));
        const auto at=geometry.sample(contact.fiber,arc);
        const double value=contact.side*contact.distance+double(seam.transport(at.point,contact.hit))
                           +double(at.turn)-double(*turn)+(family[size_t(contact.fiber)]==1?options.verticalOffset:0.);
        auto& pair=pairs[{contact.fiber,contact.surface}];
        pair.first.push_back(value);pair.second.push_back(contact.distance);
    }
    for(auto& [key,pair]:pairs){
        auto& [values,distances]=pair;
        const double target=medianInPlace(values);
        const double distance=medianInPlace(distances);
        const double contactWeight=options.weight*(options.dampByWindingDistance?std::min(1.,1./(distance*distance)):1.);
        const double floor=std::floor(target),fraction=target-floor;
        const auto node=surfaceNode+key.second;
        out.a.push_back(key.first);out.b.push_back(node);out.target.push_back(int64_t(floor));
        out.weight.push_back(contactWeight*(1-fraction));
        if(fraction>0){
            out.a.push_back(key.first);out.b.push_back(node);out.target.push_back(int64_t(floor)+1);
            out.weight.push_back(contactWeight*fraction);
        }
        out.pairFiber.push_back(key.first);out.pairSurface.push_back(key.second);
        out.pairSamples.push_back(int64_t(values.size()));out.pairTarget.push_back(target);
        ++out.pairs;
    }
    std::map<std::pair<int64_t,int64_t>,std::vector<double>> shared;
    for(const auto& overlap:overlaps){
        checkSurface(overlap.first);checkSurface(overlap.second);
        if(overlap.first==overlap.second)throw std::invalid_argument("a surface cannot overlap itself");
        ++out.overlapPoints;
        const auto first=surfaceTurnAt(surfaces[size_t(overlap.first)],overlap.firstColumn,overlap.firstRow,overlap.point,seam);
        const auto second=surfaceTurnAt(surfaces[size_t(overlap.second)],overlap.secondColumn,overlap.secondRow,overlap.point,seam);
        if(!first||!second){++out.overlapPointsWithoutTurn;continue;}
        // Node order: the step from the lower surface node to the higher one.
        const bool swap=overlap.first>overlap.second;
        const double step=double(*first-*second);
        shared[{std::min(overlap.first,overlap.second),std::max(overlap.first,overlap.second)}].push_back(swap?-step:step);
    }
    for(auto& [key,values]:shared){
        const auto [low,high]=std::minmax_element(values.begin(),values.end());
        if(*low!=*high)++out.overlapPairsDisagreeing;
        const double target=std::round(medianInPlace(values));
        out.a.push_back(surfaceNode+key.first);out.b.push_back(surfaceNode+key.second);
        out.target.push_back(int64_t(target));out.weight.push_back(overlapWeight);
        ++out.overlapPairs;
    }
    return out;
}
}
