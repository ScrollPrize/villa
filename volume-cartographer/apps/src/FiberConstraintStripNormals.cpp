#include "FiberConstraintStripNormals.hpp"
#include <opencv2/core.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>

using namespace vc::fiber_tracer;
using Json=nlohmann::json;
namespace {
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point a){return std::chrono::duration<double>(Clock::now()-a).count();}
}

vc::lasagna::NormalSample stripNormalAt(const StripNormals& strips,size_t source,const PolylineArcGeometry& g,double arc)
{
    vc::lasagna::NormalSample sample;
    const auto& normals=strips[source];
    if(normals.size()!=g.points.size()||normals.size()<2){sample.reason="fiber too short for strip normals";return sample;}
    const auto at=samplePolylineArc(g,arc);
    const size_t s=std::min(at.segmentIndex,normals.size()-2);
    const double span=g.vertexArcs[s+1]-g.vertexArcs[s];
    const double f=span>0?std::clamp((arc-g.vertexArcs[s])/span,0.,1.):0.;
    cv::Vec3d n=normals[s]*(1.-f)+normals[s+1]*f;
    const double length=cv::norm(n);
    if(!(length>1e-9)){n=normals[f<.5?s:s+1];}
    else n/=length;
    sample.normal=n;sample.valid=true;return sample;
}


ExtractionStripNormals solveExtractionStripNormals(const Json& cfg,const std::vector<std::string>& ids,
    const std::vector<FiberletCropTraceLine>& lines,const vc::lasagna::LasagnaNormalSampler& normals,
    const vc::lasagna::LasagnaChannelBinding* presence,const size_t workers)
{
    const auto normalSource=cfg.value("normal_source",std::string("lasagna"));
    if(normalSource!="geometry"&&normalSource!="fused")throw std::invalid_argument("strip normals need normal_source geometry or fused");
    const double fiberStripes=std::max(1.,double(lines.size())/64.);
    ExtractionStripNormals out;
    const auto stripStarted=Clock::now();
    auto& options=out.options;
    options.twistWeight=cfg.value("strip_twist_weight",options.twistWeight);
    options.lateralWeight=cfg.value("strip_lateral_weight",options.lateralWeight);
    options.maxIterations=cfg.value("strip_iterations",options.maxIterations);
    options.smoothingSigma=cfg.value("strip_smoothing_sigma",options.smoothingSigma);
    options.resampleSpacing=cfg.value("strip_resample_spacing",options.resampleSpacing);
    auto& polylines=out.polylines;polylines.assign(lines.size(),{});
    for(size_t i=0;i<lines.size();++i)polylines[i]=lines[i].pointsBaseXYZ;
    // "fused": the predicted sheet axis at every chain node, weighted by the
    // prediction's presence between presence_floor (weight 0) and
    // presence_full (weight 1); nodes without a prediction keep weight 0.
    auto& targets=out.targets;
    Json fusion;
    if(normalSource=="fused"){
        if(!presence)throw std::invalid_argument("normal_source fused requires the prediction's presence channel");
        options.axisWeight=cfg.value("fused_axis_weight",options.axisWeight);
        const double floor=cfg.value("fused_presence_floor",0.);
        const double full=cfg.value("fused_presence_full",128.);
        if(!(full>floor)||floor<0.)throw std::invalid_argument("fused_presence_full must exceed fused_presence_floor >= 0");
        // The prediction is sampled on the traced vertices themselves (they lie in
        // the sheet; the smoothed chain may not) and gathered per chain node as
        // the principal axis of the presence-weighted outer products of the
        // vertex axes assigned to the node (nearest arc).
        // Chains (smoothing + resampling) per fiber in parallel; the solve recomputes them identically.
        const auto chainStarted=Clock::now();
        std::vector<vc::fiber_tracer::FiberStripChain> chains(lines.size());
        cv::parallel_for_(cv::Range(0,int(lines.size())),[&](const cv::Range& range){
            for(int i=range.start;i<range.end;++i)chains[size_t(i)]=vc::fiber_tracer::fiberStripChain(polylines[size_t(i)],options);
        },fiberStripes);
        const double chainSeconds=elapsed(chainStarted);
        std::vector<cv::Vec3d> vertices;std::vector<std::pair<size_t,size_t>> owner;
        size_t vertexTotal=0;for(const auto& line:polylines)vertexTotal+=line.size();
        vertices.reserve(vertexTotal);owner.reserve(vertexTotal);
        targets=std::make_unique<std::vector<std::vector<vc::fiber_tracer::FiberStripAxisTarget>>>(lines.size());
        for(size_t i=0;i<lines.size();++i){
            (*targets)[i].resize(chains[i].points.size());
            for(size_t j=0;j<polylines[i].size();++j){vertices.push_back(polylines[i][j]);owner.push_back({i,j});}
        }
        // Vertices in spatial order (Morton order of 256-voxel cells): slices of
        // neighbouring vertices let the workers share decoded prediction chunks
        // instead of each reading its own region of the volume. Every sample
        // depends on its own point only, so the order changes no value.
        std::vector<size_t> order(vertices.size());
        {
            std::vector<std::pair<uint64_t,size_t>> keyed(vertices.size());
            cv::parallel_for_(cv::Range(0,int(workers)),[&](const cv::Range& range){
                for(int w=range.start;w<range.end;++w)
                    for(size_t v=size_t(w)*vertices.size()/workers;v<(size_t(w)+1)*vertices.size()/workers;++v){
                        uint64_t code=0;
                        for(int bit=0;bit<21;++bit)for(int k=0;k<3;++k){
                            const auto c=uint64_t(std::max(0.,std::floor(vertices[v][k]/256.)));
                            code|=((c>>bit)&1u)<<(3*bit+k);
                        }
                        keyed[v]={code,v};
                    }
            },int(workers));
            std::sort(keyed.begin(),keyed.end());
            for(size_t v=0;v<keyed.size();++v)order[v]=keyed[v].second;
        }
        // Progress of one sampling pass: a line whenever another 2 % of its slices is done.
        const auto sampled=[&](const char* phase,std::atomic<size_t>& done,size_t slices,Clock::time_point started){
            const auto now=done.fetch_add(1)+1;
            if(now*50/slices!=(now-1)*50/slices||now==slices)
                std::cout<<Json{{"event","fused_sampling_progress"},{"phase",phase},{"slices",now},{"total",slices},
                    {"elapsed_seconds",elapsed(started)}}.dump()<<std::endl;
        };
        // Axes and presence, sampled per slice on worker threads, both from the same
        // slice: the prediction stores every channel in one chunk, so one pass decodes
        // each chunk once (two passes decoded the whole prediction twice). Chunk
        // decoding happens on the calling thread, so one big batch would be serial.
        const auto axesStarted=Clock::now();
        std::vector<vc::lasagna::NormalSampleWithDerivative> axes(vertices.size());
        std::vector<std::vector<float>> presenceValues(vertices.size());
        std::atomic<int64_t> axesNanos{0},presenceNanos{0};
        {
            const size_t slices=std::max<size_t>(1,std::min(workers*64,vertices.size()));
            std::atomic<size_t> done{0};
            cv::parallel_for_(cv::Range(0,int(slices)),[&](const cv::Range& range){
                for(int sIdx=range.start;sIdx<range.end;++sIdx){
                    const size_t begin=size_t(sIdx)*vertices.size()/slices,end=(size_t(sIdx)+1)*vertices.size()/slices;
                    if(begin<end){
                        std::vector<cv::Vec3d> slice;slice.reserve(end-begin);
                        for(size_t k=begin;k<end;++k)slice.push_back(vertices[order[k]]);
                        auto t=Clock::now();
                        std::vector<vc::lasagna::NormalSampleWithDerivative> values;
                        (void)normals.sampleNormalBatch(slice,false,1,values);
                        for(size_t j=0;j<values.size();++j)axes[order[begin+j]]=std::move(values[j]);
                        axesNanos+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
                        t=Clock::now();
                        std::vector<cv::Vec3f> sliceF;sliceF.reserve(slice.size());
                        for(const auto& p:slice)sliceF.push_back(cv::Vec3f(p));
                        std::vector<std::vector<float>> presences;
                        vc::lasagna::sampleLasagnaVectorBatch({*presence},sliceF,presences,false);
                        for(size_t j=0;j<presences.size();++j)presenceValues[order[begin+j]]=std::move(presences[j]);
                        presenceNanos+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
                    }
                    sampled("axes_presence",done,slices,axesStarted);
                }
            },double(slices));
        }
        // Wall time of the pass, split by the workers' time in each sampler.
        const double passSeconds=elapsed(axesStarted),workerSeconds=double(axesNanos+presenceNanos)*1e-9;
        const double axesSeconds=workerSeconds>0?passSeconds*double(axesNanos)*1e-9/workerSeconds:passSeconds;
        const double presenceSeconds=passSeconds-axesSeconds;
        std::cout<<"fused sampling chain_seconds="<<chainSeconds<<" axes_seconds="<<axesSeconds<<" presence_seconds="<<presenceSeconds<<" vertices="<<vertices.size()<<std::endl;
        // Per fiber in parallel: gather the vertex axes into each chain node's
        // presence-weighted scatter matrix and take its principal axis.
        const auto gatherStarted=Clock::now();
        std::vector<size_t> fiberFirstVertex(lines.size()+1,0);
        for(size_t i=0;i<lines.size();++i)fiberFirstVertex[i+1]=fiberFirstVertex[i]+polylines[i].size();
        std::atomic<size_t> verticesWithAxisCount{0},withAxisCount{0};std::atomic<double> weightSumTotal{0.};
        cv::parallel_for_(cv::Range(0,int(lines.size())),[&](const cv::Range& range){
            for(int fi=range.start;fi<range.end;++fi){
                const size_t i=size_t(fi);const auto& chain=chains[i];
                if(chain.points.empty())continue;
                std::vector<cv::Matx33d> scatter(chain.points.size(),cv::Matx33d::zeros());
                std::vector<double> weightSums(chain.points.size(),0.);std::vector<size_t> counts(chain.points.size(),0);
                size_t local=0;
                for(size_t vertex=0;vertex<polylines[i].size();++vertex){
                    const size_t j=fiberFirstVertex[i]+vertex;
                    const double arc=chain.vertexArc[vertex];
                    const auto it=std::lower_bound(chain.arc.begin(),chain.arc.end(),arc);
                    size_t k=size_t(it-chain.arc.begin());
                    if(k==chain.arc.size())k=chain.arc.size()-1;
                    else if(k>0&&arc-chain.arc[k-1]<chain.arc[k]-arc)--k;
                    ++counts[k];
                    if(!axes[j].sample.valid||presenceValues[j].empty())continue;
                    const double w=std::clamp((double(presenceValues[j][0])-floor)/(full-floor),0.,1.);
                    if(!(w>0.))continue;
                    const cv::Vec3d a=axes[j].sample.normal;
                    scatter[k]+=w*cv::Matx33d(a[0]*a[0],a[0]*a[1],a[0]*a[2],a[1]*a[0],a[1]*a[1],a[1]*a[2],a[2]*a[0],a[2]*a[1],a[2]*a[2]);
                    weightSums[k]+=w;++local;
                }
                verticesWithAxisCount.fetch_add(local);
                size_t nodesWithAxis=0;double fiberWeight=0.;
                for(size_t k=0;k<chain.points.size();++k){
                    if(!(weightSums[k]>0.)||!counts[k])continue;
                    cv::Vec3d eigenvalues;cv::Matx33d eigenvectors;
                    cv::eigen(scatter[k],eigenvalues,eigenvectors);
                    auto& target=(*targets)[i][k];
                    target.axis=cv::Vec3d(eigenvectors(0,0),eigenvectors(0,1),eigenvectors(0,2));
                    target.weight=weightSums[k]/double(counts[k]);
                    ++nodesWithAxis;fiberWeight+=target.weight;
                }
                withAxisCount.fetch_add(nodesWithAxis);
                double expected=weightSumTotal.load();while(!weightSumTotal.compare_exchange_weak(expected,expected+fiberWeight)){}
            }
        },fiberStripes);
        size_t nodes=0;for(const auto& chain:chains)nodes+=chain.points.size();
        const size_t verticesWithAxis=verticesWithAxisCount.load(),withAxis=withAxisCount.load();const double weightSum=weightSumTotal.load();
        const double gatherSeconds=elapsed(gatherStarted);
        std::cout<<"fused gather seconds="<<gatherSeconds<<" nodes="<<nodes<<" nodes_with_axis="<<withAxis<<std::endl;
        fusion=Json{{"axis_weight",options.axisWeight},{"presence_floor",floor},{"presence_full",full},
            {"chain_seconds",chainSeconds},{"axes_seconds",axesSeconds},{"presence_seconds",presenceSeconds},{"gather_seconds",gatherSeconds},
            {"vertices",vertices.size()},{"vertices_with_axis",verticesWithAxis},
            {"chain_nodes",nodes},{"nodes_with_axis",withAxis},{"mean_axis_weight",withAxis?weightSum/withAxis:0.}};
        // Signed anchors transported from an independently resolved fiber
        // volume: {"<fiber uuid>": [[arc_base, nx, ny, nz, weight], ...]}. They
        // replace the free axis at their nearest chain node and fix its sign.
        if(cfg.contains("normal_anchors")){
            const double anchorWeight=cfg.value("fused_anchor_weight",100.);
            std::ifstream in(cfg.at("normal_anchors").get<std::string>());
            if(!in)throw std::runtime_error("cannot read normal_anchors");
            const Json anchors=Json::parse(in);
            std::map<std::string,size_t> index;for(size_t i=0;i<ids.size();++i)index[ids[i]]=i;
            std::vector<std::vector<cv::Vec3d>> sums(lines.size());std::vector<std::vector<double>> anchorWeights(lines.size());
            for(size_t i=0;i<lines.size();++i){sums[i].assign(chains[i].points.size(),cv::Vec3d(0,0,0));anchorWeights[i].assign(chains[i].points.size(),0.);}
            size_t used=0,unknown=0;
            for(const auto& [id,list]:anchors.items()){
                const auto it=index.find(id);
                if(it==index.end()){++unknown;continue;}
                const size_t i=it->second;const auto& chain=chains[i];
                if(chain.points.empty())continue;
                for(const auto& entry:list){
                    const double arc=entry.at(0).get<double>();
                    cv::Vec3d a(entry.at(1).get<double>(),entry.at(2).get<double>(),entry.at(3).get<double>());
                    const double w=entry.size()>4?entry.at(4).get<double>():1.;
                    const double length=cv::norm(a);
                    if(!(length>0.)||!(w>0.))continue;
                    const auto pos=std::lower_bound(chain.arc.begin(),chain.arc.end(),arc);
                    size_t k=size_t(pos-chain.arc.begin());
                    if(k==chain.arc.size())k=chain.arc.size()-1;
                    else if(k>0&&arc-chain.arc[k-1]<chain.arc[k]-arc)--k;
                    sums[i][k]+=a*(w/length);anchorWeights[i][k]+=w;++used;
                }
            }
            size_t anchoredNodes=0;
            for(size_t i=0;i<lines.size();++i)for(size_t k=0;k<chains[i].points.size();++k){
                if(!(anchorWeights[i][k]>0.)||!(cv::norm(sums[i][k])>0.))continue;
                auto& target=(*targets)[i][k];
                target.axis=sums[i][k]/cv::norm(sums[i][k]);target.weight=anchorWeight*anchorWeights[i][k];target.fixed=true;++anchoredNodes;
            }
            fusion["anchors"]=Json{{"weight",anchorWeight},{"anchors_used",used},{"anchors_for_unknown_fibers",unknown},{"anchored_nodes",anchoredNodes}};
        }
        if(cfg.contains("neighbour_normals")){
            // Signed normals of other fibers (neighbour_normals: the store of a neighbours
            // stage, its run selected by neighbour_run when it holds several), gathered per chain node with a Gaussian of neighbour_sigma along
            // the arc: the signed mean direction, weight neighbour_weight * min(1, summed
            // Gaussian) * |mean| / summed Gaussian (agreement of the samples).
            const double neighbourWeight=cfg.value("neighbour_weight",100.),sigma=cfg.value("neighbour_sigma",32.);
            if(!(sigma>0.)||neighbourWeight<0.)throw std::invalid_argument("neighbour_sigma must be positive and neighbour_weight >= 0");
            size_t unknown=0;
            vc::fiber_tracer::StoredStripRun used;
            const auto inferred=vc::fiber_tracer::readStoredStripSamples(cfg.at("neighbour_normals").get<std::string>(),"neighbours",
                cfg.contains("neighbour_run")?std::optional<std::string>(cfg.at("neighbour_run").get<std::string>()):std::nullopt,ids,unknown,&used,
                workers);
            out.neighbourRun=used;
            std::atomic<size_t> nodesTotal{0};
            cv::parallel_for_(cv::Range(0,int(lines.size())),[&](const cv::Range& range){
                for(int fi=range.start;fi<range.end;++fi){
                    const size_t i=size_t(fi);
                    nodesTotal+=vc::fiber_tracer::setFiberNeighbourTargets(chains[i],inferred.fiber(i),neighbourWeight,sigma,(*targets)[i]);
                }
            },fiberStripes);
            fusion["neighbours"]=Json{{"weight",neighbourWeight},{"sigma",sigma},{"nodes",nodesTotal.load()},{"for_unknown_fibers",unknown}};
        }
    }
    // Progress: a line whenever another 2 % of the fibers is solved.
    const auto solveStarted=Clock::now();
    const auto solved=vc::fiber_tracer::solveFiberStripNormals(polylines,options,int(workers),targets.get(),
        [&](std::int64_t done,std::int64_t total){
            if(done*50/total!=(done-1)*50/total||done==total)
                std::cout<<Json{{"event","strip_solve_progress"},{"fibers",done},{"total",total},
                    {"elapsed_seconds",elapsed(solveStarted)}}.dump()<<std::endl;
        });
    out.strips.assign(lines.size(),{});
    size_t degenerate=0,unconverged=0;double cost=0;
    for(size_t i=0;i<lines.size();++i){out.strips[i]=solved[i].normals;degenerate+=solved[i].normals.empty();unconverged+=!solved[i].normals.empty()&&!solved[i].converged;cost+=solved[i].finalCost;}
    out.metadata=Json{{"source",normalSource},{"twist_weight",options.twistWeight},{"lateral_weight",options.lateralWeight},
        {"smoothing_sigma",options.smoothingSigma},{"resample_spacing",options.resampleSpacing},
        {"max_iterations",options.maxIterations},{"fibers",lines.size()},{"degenerate_fibers",degenerate},
        {"unconverged_fibers",unconverged},{"final_cost",cost},{"seconds",elapsed(stripStarted)}};
    if(!fusion.is_null())out.metadata["fusion"]=fusion;
    return out;
}

std::vector<std::vector<vc::fiber_tracer::FiberStripSample>> extractionStripSamples(const ExtractionStripNormals& solved,
    const StripNormals& strips,const std::vector<vc::fiber_tracer::PolylineArcGeometry>& geometries,const double step){
    if(!(step>0.))throw std::invalid_argument("strip_samples_spacing must be positive");
    const auto& targets=solved.targets;
    std::vector<std::vector<vc::fiber_tracer::FiberStripSample>> samples(geometries.size());
    cv::parallel_for_(cv::Range(0,int(geometries.size())),[&](const cv::Range& range){
        for(int fi=range.start;fi<range.end;++fi){
            const size_t i=size_t(fi);const auto& g=geometries[i];
            vc::fiber_tracer::FiberStripChain chain;
            if(targets)chain=vc::fiber_tracer::fiberStripChain(solved.polylines[i],solved.options);
            for(double arc=0.;arc<=g.length();arc+=step){
                const auto n=stripNormalAt(strips,i,g,arc);
                if(!n.valid)continue;
                cv::Vec3d prediction{0,0,0};
                if(targets&&!chain.arc.empty()&&chain.arc.size()==(*targets)[i].size()){
                    const auto k=size_t(std::lower_bound(chain.arc.begin(),chain.arc.end(),arc)-chain.arc.begin());
                    const size_t nearest=k==0?0:k>=chain.arc.size()?chain.arc.size()-1:(arc-chain.arc[k-1]<chain.arc[k]-arc?k-1:k);
                    const auto& t=(*targets)[i][nearest];
                    if(t.weight>0.&&cv::norm(t.axis)>0.)prediction=t.axis/cv::norm(t.axis);
                }
                samples[i].push_back({arc,vc::fiber_tracer::samplePolylineArc(g,arc).point,n.normal,prediction});
            }
        }
    },std::max(1.,double(geometries.size())/64.));
    return samples;
}
