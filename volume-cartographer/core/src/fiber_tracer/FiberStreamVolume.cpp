#include "vc/core/util/CudaSampling.hpp"
#include "vc/fiber_tracer/FiberStreamVolume.hpp"
#include "vc/fiber_tracer/FiberVolumeCoverage.hpp"
#include "vc/fiber_tracer/FiberAttributes.hpp"
#include "vc/fiber_tracer/FiberReverseConsistency.hpp"
#include "vc/fiber_tracer/detail/FiberChunkTensor.hpp"
#include "vc/fiber_tracer/detail/FiberPackedStorage.hpp"
#include "vc/core/types/Volume.hpp"
#include <vc_reader/array.hpp>
#include <vc_reader/array.hpp>
#include <vc_reader/zarr.hpp>
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <tuple>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>
#include <chrono>
#include <ctime>

namespace vc::fiber_tracer {
FiberTraceConfig fiberStreamTraceConfig(FiberTraceConfig t,bool enabled) {
    if(!enabled) {
        t.replayReverseIntervalBase=0;
        t.replayReverseDelaySteps=0;
        t.replayReverseConvergenceMinBase=0;
        return t;
    }
    if(t.replayReverseIntervalBase<=0) {
        t.replayReverseIntervalBase=512;
        t.replayReverseDelaySteps=4;
        t.replayReverseConvergenceMinBase=1024;
        t.replayReverseConvergenceDistanceBase=8;
        t.replayReverseConvergenceAngleDegrees=10;
        t.replayReverseConvergenceSteps=1;
    }
    t.replayReverseToStart=true;t.replayReverseAllEndpoints=true;
    t.replayReverseHistorySteps=0;
    validateFiberTraceConfig(t);
    if(t.replayReverseDelaySteps*t.stepVoxels*t.traceToBaseScale>=t.replayReverseIntervalBase)
        throw std::invalid_argument("stream reverse history must be shorter than its checkpoint interval");
    return t;
}
namespace {
using Json=nlohmann::json;
using Vec=cv::Vec3d;
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point begin){return std::chrono::duration<double>(Clock::now()-begin).count();}
Vec unit(Vec v){return v/std::max(cv::norm(v),1e-9);}
Json vectorJson(const Vec& p){return {p[0],p[1],p[2]};}
Vec vectorOf(const Json& j){return {j[0].get<double>(),j[1].get<double>(),j[2].get<double>()};}
std::string tileName(const std::array<int,3>& k){return std::to_string(k[0])+"_"+std::to_string(k[1])+"_"+std::to_string(k[2]);}

// One OS pool for all computational jobs. No task waits for another task.
// A cache miss registers a continuation and releases its worker immediately.
// Jobs run oldest tile first (priority = tile sequence, 0 for tile-independent
// jobs), then by tier, then in submission order, so old tiles finish and close
// before newer tiles take workers.
class WorkQueue {
    std::mutex mutex;
    std::condition_variable ready;
    std::map<std::tuple<uint64_t,size_t,uint64_t>,std::function<void()>> queue;
    uint64_t order=0;
    std::vector<std::thread> threads;
    std::exception_ptr error;
    bool stopping=false;
    std::atomic_bool& cancel;
public:
    std::array<std::atomic<double>,4> workSeconds{};
    std::array<std::atomic<uint64_t>,4> jobs{};
    std::atomic<int> busy{0};
    std::atomic<size_t> queued{0};
    explicit WorkQueue(size_t count,std::atomic_bool& stop):cancel(stop) {
        for(size_t i=0;i<count;++i)threads.emplace_back([this]{
            while(true) {
                std::function<void()> job;size_t tier=0;
                {
                    std::unique_lock lock(mutex);
                    ready.wait(lock,[&]{return stopping||!queue.empty();});
                    if(stopping)return;
                    auto first=queue.begin();tier=std::get<1>(first->first);
                    job=std::move(first->second);queue.erase(first);--queued;++busy;
                }
                if(cancel.load()){--busy;continue;}
                const auto begin=Clock::now();
                try{job();}catch(...){std::lock_guard lock(mutex);if(!error)error=std::current_exception();cancel=true;}
                workSeconds[tier].fetch_add(seconds(begin));++jobs[tier];--busy;
            }
        });
    }
    ~WorkQueue(){stop();}
    size_t size()const{return threads.size();}
    // Fewer runnable or running jobs than workers: some worker is (about to be) idle.
    bool starving()const{return queued.load()+size_t(std::max(0,busy.load()))<threads.size();}
    void push(uint64_t priority,size_t tier,std::function<void()> job) {
        {std::lock_guard lock(mutex);if(stopping||cancel.load())return;
            queue.emplace(std::make_tuple(priority,tier,order++),std::move(job));++queued;}
        ready.notify_one();
    }
    void rethrow(){std::lock_guard lock(mutex);if(error)std::rethrow_exception(error);}
    void stop() {
        {std::lock_guard lock(mutex);stopping=true;queue.clear();queued=0;}
        ready.notify_all();for(auto&t:threads)if(t.joinable())t.join();
    }
};

// Collision checks against the CT volume: nearest voxels of one opened level, with a
// plain blocking read. Zero is outside the scroll, and so is any point outside the array.
class CTChecks {
    std::shared_ptr<Volume> volume;
    vcr::zarr::OpenedArray ct;
    static vcr::zarr::OpenedArray open(const Volume& v,int level) {
        try {
            return v.openPhysicalLevel(level);
        } catch(const std::out_of_range&) {
            throw std::invalid_argument("CT level unavailable");
        }
    }
public:
    CTChecks(const std::string& path,int requestedLevel):
        volume(Volume::Open(path)),
        ct(open(*volume,requestedLevel)) {
        if(ct.meta.type.kind!='u'||ct.meta.itemsize()!=1)throw std::invalid_argument("CT checks read uint8 volumes");
    }
    void sample(const std::vector<Vec>& points,std::vector<uint8_t>& outside) {
        std::vector<double> coords;coords.reserve(points.size()*3);
        for(const auto& p:points)for(int axis=0;axis<3;++axis)coords.push_back(ct.placement.fromLevel0(axis,p[2-axis]));
        std::vector<uint8_t> values(points.size());
        vc::cuda::sampleNearest(*ct.array,vc::cuda::toolReader(ct),coords.data(),points.size(),values.data());
        outside.resize(points.size());
        for(size_t i=0;i<points.size();++i)outside[i]=values[i]==0;
    }
};

struct Tile;
struct Pair;
struct Direction {
    Pair* pair=nullptr;
    int half=0,streak=0,outsideStreak=0;
    Vec direction,previous;
    std::unique_ptr<FiberTraceCursor> cursor;
    std::deque<FiberTraceCommit> pending;
    std::vector<Vec> points;
    std::vector<double> widths; // running means used only by live coverage checks
    FiberPathAttributes attributes;
    std::vector<uint8_t> outside;
    bool traceDone=false;
    std::string reason;
    double widthMean=0;uint64_t widthCount=1;
    std::optional<FiberReverseCheckSchedule> reverse;
    bool reverseFinished=false;
};
struct Tile {
    std::array<int,3> key;
    uint64_t sequence=0; // opening order; lower runs first
    std::vector<FiberChunkSeedFit> seeds;
    std::deque<size_t> pending;
    size_t remaining=0;
    bool scheduled=false;
    Json pieces=Json::array();
    std::mutex piecesMutex;
};
struct Pair {
    int64_t id;
    std::shared_ptr<Tile> tile;
    Vec seed,dir;double width;
    Direction half[2];
    std::atomic<int> unfinished{2};
    bool prepared=false,resampled=false;
    FiberPathAttributes attributes;
    std::vector<uint8_t> combinedOutside;
    std::vector<std::pair<std::shared_ptr<Tile>,size_t>> waiters;
};

class Stream {
    const FiberPredictionSource& predictions;
    const vc::lasagna::NormalSampler& normals;
    FiberTraceConfig trace;
    FiberChunkTraceConfig chunks;
    Json options;
    const std::vector<std::array<int,3>>& keys;
    std::filesystem::path output;
    std::atomic_bool& cancel;
    double scale,grid,radius,spread,maximum,tolerance;
    int decisionSteps;
    Vec lo,hi;
    size_t workers,capacity,seedWorkers,maxOpen,admitBatch,cursor=0,loading=0;
    uint64_t nextTile=1;
    WorkQueue pool;
    CTChecks ct;
    FiberVolumeCoverage coverage;
    std::mutex admission,publish;
    std::deque<std::shared_ptr<Pair>> publishQueue;
    bool publishing=false;
    std::vector<std::shared_ptr<Tile>> open;
    std::map<int64_t,std::shared_ptr<Pair>> active;
    std::set<std::string> done;
    int64_t nextPair=0;
    std::atomic<int64_t> nextFiber{0};
    std::atomic<uint64_t> epoch{1},finishedTiles{0},pieces{0},startedPairs{0},finishedPairs{0},candidates{0},covered{0},checks{0};
    std::atomic<size_t> peakActive{0};
    std::atomic<double> kept{0};
    std::atomic<uint64_t> reverseChecks{0},reverseFailed{0},reverseConverged{0},reverseTailChecks{0},reverseHistoryOnly{0};
    std::atomic<double> reverseSeconds{0},reverseTravel{0};
    std::mutex reasonMutex;
    std::map<std::string,uint64_t> reasons;
    Clock::time_point began=Clock::now();
    std::clock_t cpuBegin=std::clock();

    // Open the next tile only when the open tiles cannot keep every worker busy:
    // all open tiles still loading, or fewer queued and running jobs than workers
    // while fiber capacity remains. max_open only bounds memory.
    bool needWork() const { // admission held
        return open.size()==loading || (active.size()<capacity && pool.starving());
    }
    void loadMore() { // admission held
        while(loading<seedWorkers && open.size()<maxOpen && cursor<keys.size() && needWork()) {
            auto k=keys[cursor++];if(done.count(tileName(k)))continue;
            auto tile=std::make_shared<Tile>();tile->key=k;tile->sequence=nextTile++;open.push_back(tile);++loading;
            pool.push(tile->sequence,2,[this,tile]{
                FiberChunkPaths bounds;bounds.key=tile->key;
                for(int a=0;a<3;++a){bounds.lo[a]=tile->key[a]*chunks.coreBase-chunks.haloBase;
                    bounds.hi[a]=(tile->key[a]+1)*chunks.coreBase+chunks.haloBase;}
                const auto* field=dynamic_cast<const FiberPredictionField*>(&predictions);
                const auto* normalField=dynamic_cast<const vc::lasagna::LasagnaNormalSampler*>(&normals);
                if(!field||!normalField)throw std::invalid_argument("native seeds require channel fields");
                detail::FiberChunkTensor tensor(*field,*normalField,bounds.lo/scale,bounds.hi/scale,true);
                tile->seeds=findFiberChunkSeeds(tensor,tensor,predictions,bounds,chunks,scale,true);
                std::erase_if(tile->seeds,[&](const auto& seed){
                    for(int a=0;a<3;++a)if(seed.point[a]<tile->key[a]*chunks.coreBase||seed.point[a]>=(tile->key[a]+1)*chunks.coreBase)return true;
                    return false;
                });
                std::lock_guard lock(admission);--loading;tile->remaining=tile->seeds.size();candidates+=tile->remaining;
                for(size_t i=0;i<tile->seeds.size();++i)tile->pending.push_back(i);
                if(tile->remaining==0)save(tile);else scheduleAdmission(tile);
                loadMore();
            });
        }
    }
    void scheduleAdmission(const std::shared_ptr<Tile>& tile) { // admission held
        if(tile->scheduled||tile->pending.empty())return;
        tile->scheduled=true;pool.push(tile->sequence,1,[this,tile]{admit(tile);});
    }
    void save(const std::shared_ptr<Tile>& tile) { // admission held; no remaining users
        std::erase(open,tile);
        pool.push(0,1,[this,tile]{
            detail::writeFiberPacked(output/"tiles"/(tileName(tile->key)+".msgpack.zst"),
                Json{{"version",2},{"attribute_schema_version",1},{"reverse_policy",reversePolicy()},
                    {"coordinate_units","base_voxels"},{"pieces",std::move(tile->pieces)}});
            ++finishedTiles;
        });
    }
    void admit(const std::shared_ptr<Tile>& tile) {
        std::unique_lock lock(admission);tile->scheduled=false;
        for(size_t n=0;n<admitBatch&&!tile->pending.empty()&&active.size()<capacity;++n) {
            const auto index=tile->pending.front();tile->pending.pop_front();const auto& s=tile->seeds[index];
            const Vec p=s.point,dir=s.direction;const double width=s.width*scale;
            bool outside=false;for(int a=0;a<3;++a)outside|=p[a]<lo[a]||p[a]>=hi[a];
            lock.unlock();
            const bool isCovered=outside||coverage.owner(p,dir,radius,width,tolerance)>=0;
            lock.lock();
            if(isCovered) {
                ++covered;if(--tile->remaining==0)save(tile);continue;
            }
            if(active.size()>=capacity){tile->pending.push_front(index);break;}
            std::shared_ptr<Pair> blocker;
            for(const auto& [id,other]:active)if(cv::norm(other->seed-p)<spread &&
                FiberVolumeCoverage::compatibleWidth(other->width,width,tolerance)){blocker=other;break;}
            if(blocker){blocker->waiters.emplace_back(tile,index);continue;}
            auto pair=std::make_shared<Pair>();pair->id=nextPair++;pair->tile=tile;pair->seed=p;pair->dir=dir;pair->width=width;
            active.emplace(pair->id,pair);++startedPairs;peakActive=std::max(peakActive.load(),active.size());
            for(int half=0;half<2;++half) {
                auto& d=pair->half[half];d.pair=pair.get();d.half=half;d.direction=half?-dir:dir;d.previous=p;
                d.points.push_back(p);d.widths.push_back(width);d.widthMean=width;
                d.attributes.widths.push_back(width);d.attributes.normals.push_back({});d.attributes.normalValid.push_back(false);
                if(trace.replayReverseIntervalBase>0)
                    d.reverse.emplace(trace.replayReverseIntervalBase,trace.replayReverseDelaySteps);
                pool.push(pair->tile->sequence,0,[this,pair,half]{check(pair,half);});
            }
        }
        if(active.size()<capacity)scheduleAdmission(tile);
        loadMore();
    }
    void advance(const std::shared_ptr<Pair>& pair,int half) {
        auto& d=pair->half[half];
        if(d.pending.empty()&&!d.traceDone) {
            if(!d.cursor) {auto config=trace;config.initialWidthMean=pair->width/scale;config.preserveInitialDirection=true;
                const auto normal=normals.sampleNormal(pair->seed/scale);
                d.attributes.normals[0]=normal.normal;d.attributes.normalValid[0]=normal.valid;
                d.cursor=std::make_unique<FiberTraceCursor>(predictions,pair->seed/scale,d.direction,maximum/scale,config,&normals);}
            d.traceDone=d.cursor->advance();
            for(auto& c:d.cursor->takeCommitted())d.pending.push_back(std::move(c));
        }
        while(!d.pending.empty()) {
            const auto c=d.pending.front();d.pending.pop_front();
            d.attributes.lengths.push_back(cv::norm(c.point*scale-d.points.back()));
            d.attributes.widths.push_back(c.sampledWidth*scale);
            d.attributes.normals.push_back(c.normal);d.attributes.normalValid.push_back(c.normalValid);
            d.attributes.quality.push_back(c.modulatedPresence);d.attributes.costs.push_back(c.stepCost);
            d.points.push_back(c.point*scale);d.widths.push_back(c.widthMean*scale);
            d.widthMean=c.widthMean*scale;d.widthCount=uint64_t(c.step)+1;
            d.direction=unit(d.points.back()-d.points[d.points.size()-2]);
            if(!verifyReverse(d,false)){end(pair,half);return;}
            if(c.step%decisionSteps==0){pool.push(pair->tile->sequence,0,[this,pair,half]{check(pair,half);});return;}
        }
        if(d.traceDone) {
            const auto& r=d.cursor->result();d.reason=r.reason;
            if(r.points.size()>d.points.size())throw std::logic_error("cursor missed committed geometry");
            std::vector<Vec> finalPoints;for(const auto&p:r.points)finalPoints.push_back(p*scale);
            // Length clipping can shorten the last accepted segment. Carry its
            // recorded observations proportionally, without re-evaluating it.
            d.attributes=resampleFiberAttributes(fiberArc(d.points),d.attributes,fiberArc(finalPoints));
            d.points=std::move(finalPoints);
            d.widths.resize(d.points.size());
            d.widthMean=r.widthSamples?r.widthMean*scale:pair->width;d.widthCount=std::max<uint64_t>(1,r.widthSamples);
            end(pair,half);return;
        }
        pool.push(pair->tile->sequence,2,[this,pair,half]{advance(pair,half);});
    }
    void check(const std::shared_ptr<Pair>& pair,int half) {
        auto& d=pair->half[half];const auto p=d.points.back();std::vector<uint8_t> outside;
        ct.sample({p},outside);
        const auto generation=epoch.fetch_add(1);
        const bool nearHit=coverage.owner(p,d.direction,radius,d.widthMean,tolerance)>=0 ||
            coverage.liveHit(p,d.direction,radius,pair->id,generation,d.widthMean,tolerance);
        coverage.addLive(d.previous,p,pair->id,generation,d.widthMean);d.previous=p;
        d.streak=nearHit?d.streak+1:0;d.outsideStreak=outside[0]?d.outsideStreak+1:0;++checks;
        for(int a=0;a<3;++a)if(p[a]<lo[a]-4*grid||p[a]>hi[a]+4*grid)d.reason="bounds";
        if(d.reason.empty()&&d.outsideStreak>=2)d.reason="outside_ct";
        if(d.reason.empty()&&d.streak>=3)d.reason="owned_or_live";
        if(!d.reason.empty()){end(pair,half);return;}
        pool.push(pair->tile->sequence,2,[this,pair,half]{advance(pair,half);});
    }
    bool verifyReverse(Direction& d,bool terminal) {
        if(!d.reverse || d.reverseFinished)return true;
        const auto verify=[&](size_t target,size_t checked,bool){
            const auto r=verifyFiberReverseCheckpoint(predictions,normals,trace,d.points,
                target,checked,d.widthMean/scale);
            ++reverseChecks;reverseSeconds.fetch_add(r.seconds);reverseTravel.fetch_add(r.travelled);
            if(r.converged)++reverseConverged;
            if(!r.passed)++reverseFailed;
            return r.passed;
        };
        const bool tail=terminal && trace.replayReverseDelaySteps>0 &&
            (d.reason=="presence_cutoff" || d.reason=="width_cutoff" || d.reason=="invalid_width");
        bool passed;
        if(tail) {
            passed=d.reverse->stopTail(d.points,[&](size_t target,size_t checked,bool end){
                ++reverseTailChecks;return verify(target,checked,end);
            });
            if(d.reverse->historyOnly())++reverseHistoryOnly;
        } else passed=d.reverse->check(d.points,terminal,verify);
        if(terminal || !passed)d.reverseFinished=true;
        if(!passed) {
            const size_t n=d.reverse->checked()+1;
            d.points.resize(n);d.widths.resize(n);
            auto& a=d.attributes;
            a.widths.resize(n);a.normals.resize(n);a.normalValid.resize(n);
            a.quality.resize(n-1);a.costs.resize(n-1);a.lengths.resize(n-1);
            d.widthMean=d.widths.back();d.widthCount=n;
            d.reason="reverse_consistency_filtered";
        }
        return passed;
    }
    void end(const std::shared_ptr<Pair>& pair,int half) {
        auto& d=pair->half[half];
        verifyReverse(d,true);
        d.cursor.reset();d.pending.clear();
        {std::lock_guard lock(reasonMutex);++reasons[d.reason];}
        if(pair->unfinished.fetch_sub(1)==1)pool.push(pair->tile->sequence,1,[this,pair]{finish(pair);});
    }
    // Same 8-base policy samples and linear interpolation used by Python.
    void resample(Direction& d) {
        if(d.points.size()<2)return;
        std::vector<double> arc(d.points.size(),0);
        for(size_t i=1;i<arc.size();++i)arc[i]=arc[i-1]+cv::norm(d.points[i]-d.points[i-1]);
        if(arc.back()<=0)return;
        std::vector<Vec> p;std::vector<double>w,positions;size_t j=0;
        auto at=[&](double a){while(j+2<arc.size()&&arc[j+1]<a)++j;
            positions.push_back(a);
            double t=arc[j+1]>arc[j]?(a-arc[j])/(arc[j+1]-arc[j]):0;
            p.push_back(d.points[j]*(1-t)+d.points[j+1]*t);w.push_back(d.widths[j]*(1-t)+d.widths[j+1]*t);};
        for(double a=0;a<arc.back();a+=grid)at(a);at(arc.back());
        d.attributes=resampleFiberAttributes(arc,d.attributes,positions);
        d.points=std::move(p);d.widths=std::move(w);
    }
    void publishNext() {
        std::shared_ptr<Pair> pair;
        {std::lock_guard lock(publish);pair=std::move(publishQueue.front());publishQueue.pop_front();}
        finish(pair);
        std::lock_guard lock(publish);
        if(publishQueue.empty())publishing=false;
        else pool.push(0,1,[this]{publishNext();});
    }
    void finish(const std::shared_ptr<Pair>& pair) {
        auto& fw=pair->half[0];auto& bw=pair->half[1];
        if(!pair->resampled){resample(fw);resample(bw);
            pair->attributes=joinFiberAttributes(bw.attributes,fw.attributes);pair->resampled=true;}
        std::vector<Vec> p(bw.points.rbegin(),bw.points.rend());p.insert(p.end(),fw.points.begin()+1,fw.points.end());
        if(!pair->prepared) {
            if(p.size()>=48)ct.sample(p,pair->combinedOutside);
            pair->prepared=true;
            std::lock_guard lock(publish);publishQueue.push_back(pair);
            if(!publishing){publishing=true;pool.push(0,1,[this]{publishNext();});}
            return;
        }
        if(p.size()>=48) {
            const auto& outside=pair->combinedOutside;
            std::vector<double>w(bw.widths.rbegin(),bw.widths.rend());
            w.insert(w.end(),fw.widths.begin()+1,fw.widths.end());
            std::vector<uint8_t> inside(p.size(),1);
            for(size_t i=0;i<p.size();++i)for(int a=0;a<3;++a)if(p[i][a]<lo[a]||p[i][a]>hi[a])inside[i]=0;
            for(size_t i=0;i<outside.size();) {if(!outside[i]){++i;continue;}size_t j=i+1;while(j<outside.size()&&outside[j])++j;
                if(i==0||j==outside.size()||j-i>16)std::fill(inside.begin()+i,inside.begin()+j,0);i=j;}
            // Serial ownership publication only; beam/CT/live queries continue
            // independently, and geometry preparation above is parallel.
            std::vector<std::pair<size_t,size_t>> parts;
            for(size_t a=0;a<p.size();) {
                if(!inside[a]){++a;continue;}size_t b=a+1;while(b<p.size()&&inside[b])++b;
                if(b-a>=48) {
                    std::vector<uint8_t> dup(b-a),keep(b-a,1);
                    for(size_t i=a;i<b;++i) {
                        const Vec t=unit(p[std::min(i+1,b-1)]-p[i>a?i-1:a]);
                        dup[i-a]=coverage.owner(p[i],t,radius,w[i],tolerance)>=0;
                    }
                    for(size_t i=0;i<dup.size();) {if(!dup[i]){++i;continue;}size_t j=i+1;while(j<dup.size()&&dup[j])++j;
                        if(j-i>24)std::fill(keep.begin()+i+16,keep.begin()+std::max(i+16,j-16),0);i=j;}
                    for(size_t i=0;i<keep.size();) {if(!keep[i]){++i;continue;}size_t j=i+1;while(j<keep.size()&&keep[j])++j;
                        if(j-i>=48&&std::count(dup.begin()+i,dup.begin()+j,1)*2<=int(j-i))parts.emplace_back(a+i,a+j);i=j;}
                }a=b;
            }
            for(const auto&[a,b]:parts) {
                std::vector<Vec> piece(p.begin()+a,p.begin()+b);const auto id=nextFiber++;
                Json links=Json::array();links.push_back(coverage.owner(piece.front(),unit(piece[1]-piece[0]),radius+grid,w[a],tolerance));
                links.push_back(coverage.owner(piece.back(),unit(piece.back()-piece[piece.size()-2]),radius+grid,w[b-1],tolerance));
                Json points=Json::array();double length=0;
                for(size_t i=0;i<piece.size();++i){points.push_back(vectorJson(piece[i]));if(i)length+=cv::norm(piece[i]-piece[i-1]);}
                Json record{{"id",id},{"points_base",std::move(points)},
                    {"seed_base",vectorJson(pair->seed)},{"seed_direction",vectorJson(pair->dir)},
                    {"reasons",{bw.reason,fw.reason}},{"links",std::move(links)}};
                attachFiberAttributes(record,pair->attributes,a,b);
                // Preserve coverage policy independently of reported local-width
                // statistics. Resume needs the same reference used live.
                const double mean=(fw.widthMean*fw.widthCount+bw.widthMean*bw.widthCount-pair->width)/(fw.widthCount+bw.widthCount-1);
                record["fiber_attributes"]["coverage_width_reference"]=fiberAttribute(mean,"base_voxel",
                    "Parent trace committed width mean used by coverage policy; resume state, not piece width mean");
                coverage.addOwned(piece,id,mean);
                {std::lock_guard lock(pair->tile->piecesMutex);pair->tile->pieces.push_back(std::move(record));}
                ++pieces;kept.fetch_add(length);
            }
        }
        coverage.dropLive(pair->id);
        std::lock_guard lock(admission);active.erase(pair->id);++finishedPairs;
        for(auto& [tile,index]:pair->waiters)tile->pending.push_back(index);
        if(--pair->tile->remaining==0)save(pair->tile);
        for(auto& tile:open)scheduleAdmission(tile);
        loadMore();
    }
public:
    Json reversePolicy() const {
        return {{"version",1},{"enabled",trace.replayReverseIntervalBase>0},
            {"interval_base",trace.replayReverseIntervalBase},{"delay_steps",trace.replayReverseDelaySteps},
            {"normal_radius_base",trace.replayReverseNormalRadiusBase},
            {"tangential_radius_base",trace.replayReverseTangentialRadiusBase},
            {"convergence_min_base",trace.replayReverseConvergenceMinBase},
            {"convergence_distance_base",trace.replayReverseConvergenceDistanceBase},
            {"convergence_angle_degrees",trace.replayReverseConvergenceAngleDegrees},
            {"convergence_steps",trace.replayReverseConvergenceSteps}};
    }
    Stream(const FiberPredictionSource& p,const vc::lasagna::NormalSampler& n,FiberTraceConfig t,FiberChunkTraceConfig c,
        Json cfg,const std::vector<std::array<int,3>>& k,std::filesystem::path out,std::atomic_bool& stop):
        predictions(p),normals(n),trace(t),chunks(c),options(cfg),keys(k),output(std::move(out)),cancel(stop),
        scale(t.traceToBaseScale),grid(cfg.value("policy_grid_base",8.)),radius(2*grid),spread(16*grid),
        maximum(cfg.value("maximum_base",64000.)),tolerance(t.widthHardRelativeTolerance),
        decisionSteps(int(std::lround(cfg.value("decision_base",64.)/(t.stepVoxels*scale)))),
        lo(vectorOf(cfg.at("box_base_xyz")[0])),hi(vectorOf(cfg.at("box_base_xyz")[1])),
        workers(cfg.value("workers",size_t{128})),capacity(cfg.value("active_fibers",10*workers)),
        seedWorkers(cfg.value("seed_workers",size_t{8})),maxOpen(cfg.value("max_open",size_t{4096})),
        admitBatch(cfg.value("admit_batch",size_t{16})),
        pool(workers,cancel),ct(cfg.at("ct_locator").get<std::string>(),cfg.value("ct_level",2)),coverage(c.coreBase) {
        if(workers==0||capacity==0||decisionSteps<1||seedWorkers==0||maxOpen==0||admitBatch==0||tolerance<=0)
            throw std::invalid_argument("invalid native stream settings");
        std::filesystem::create_directories(output/"tiles");
        restorePages();
        const auto progress=output/"progress.json";
        if(std::filesystem::exists(progress)){std::ifstream in(progress);Json old;in>>old;nextFiber=std::max(nextFiber.load(),old.value("next_fiber_id",int64_t{0}));}
        coverage.flushOwned();
    }
    // Restores coverage from written pages. Decoding and validation run in
    // parallel; pages are applied in sorted name order so resume is deterministic.
    void restorePages() {
        struct Piece {int64_t id;double width,length;std::vector<Vec> line;};
        struct Page {std::string name;std::vector<Piece> pieces;};
        std::vector<std::filesystem::path> files;
        for(const auto& file:std::filesystem::directory_iterator(output/"tiles"))
            if(file.path().filename().string().ends_with(".msgpack.zst"))files.push_back(file.path());
        std::sort(files.begin(),files.end());
        const auto read=[&](const std::filesystem::path& path) {
            const auto data=detail::readFiberPacked(path);
            if(data.value("version",0)!=2 || data.value("attribute_schema_version",0)!=1)
                throw std::invalid_argument("stream resume requires version 2 recorded fiber attributes; old outputs cannot be reused");
            if(data.value("reverse_policy",Json{})!=reversePolicy())
                throw std::invalid_argument("stream reverse policy differs or is absent; use a fresh output directory");
            Page page;const auto name=path.filename().string();page.name=name.substr(0,name.size()-12);
            for(const auto& piece:data.at("pieces")) {
                validateStreamFiberAttributes(piece);
                const auto& coverageWidth=piece.at("fiber_attributes").at("coverage_width_reference");
                if(coverageWidth.at("units")!="base_voxel" || !coverageWidth.at("values").is_number() ||
                   !std::isfinite(coverageWidth.at("values").get<double>()) || coverageWidth.at("values").get<double>()<=0)
                    throw std::invalid_argument("invalid coverage width reference");
                Piece out{piece.at("id").get<int64_t>(),coverageWidth.at("values").get<double>(),0,{}};
                for(const auto& q:piece.at("points_base"))out.line.push_back(vectorOf(q));
                for(size_t i=1;i<out.line.size();++i)out.length+=cv::norm(out.line[i]-out.line[i-1]);
                page.pieces.push_back(std::move(out));
            }
            return page;
        };
        const size_t threads=std::max<size_t>(1,std::min<size_t>(workers,std::thread::hardware_concurrency()));
        const size_t batch=std::max<size_t>(4096,16*threads);
        std::vector<Page> pages;const auto started=Clock::now();double applying=0;
        for(size_t begin=0;begin<files.size();begin+=batch) {
            const size_t count=std::min(batch,files.size()-begin);
            pages.assign(count,{});
            std::atomic<size_t> next{0};std::exception_ptr error;std::mutex errorMutex;
            std::vector<std::thread> readers;
            for(size_t t=0;t<std::min(threads,count);++t)readers.emplace_back([&] {
                for(size_t i;(i=next.fetch_add(1))<count;) {
                    try {pages[i]=read(files[begin+i]);}
                    catch(...) {std::lock_guard lock(errorMutex);if(!error)error=std::current_exception();next=count;}
                }
            });
            for(auto& reader:readers)reader.join();
            if(error)std::rethrow_exception(error);
            const auto applyStarted=Clock::now();
            std::vector<FiberVolumeCoverage::OwnedFiber> owned;
            for(auto& page:pages) {
                for(auto& piece:page.pieces) {
                    nextFiber=std::max(nextFiber.load(),piece.id+1);++pieces;kept.fetch_add(piece.length);
                    if(!piece.line.empty())owned.push_back({std::move(piece.line),piece.id,piece.width});
                }
                done.insert(page.name);++finishedTiles;
            }
            coverage.addOwnedBulk(owned,threads);
            applying+=seconds(applyStarted);
        }
        if(!files.empty())std::cerr<<"restored "<<files.size()<<" pages in "<<seconds(started)<<" s ("<<applying<<" s applying coverage)"<<std::endl;
    }
    ~Stream(){pool.stop();}
    Json progress(bool complete=false) {
        Json r{{"finished_tiles",finishedTiles.load()},{"total_tiles",keys.size()},{"pieces",pieces.load()},
            {"kept_base",kept.load()},{"seed_candidates",candidates.load()},{"covered_seeds",covered.load()},
            {"started_pairs",startedPairs.load()},{"finished_pairs",finishedPairs.load()},{"collision_checks",checks.load()},
            {"next_fiber_id",nextFiber.load()},{"wall_seconds",seconds(began)},
            {"cpu_seconds",double(std::clock()-cpuBegin)/CLOCKS_PER_SEC},
            {"workers",workers},{"active_fiber_limit",capacity},{"peak_active_fibers",peakActive.load()},
            {"busy_workers",pool.busy.load()},{"queued_jobs",pool.queued.load()},{"complete",complete}};
        r["reverse_policy"]=reversePolicy();r["reverse_checks"]=reverseChecks.load();
        r["reverse_failed"]=reverseFailed.load();r["reverse_converged"]=reverseConverged.load();
        r["reverse_seconds"]=reverseSeconds.load();r["reverse_travel_base"]=reverseTravel.load();
        r["reverse_tail_checks"]=reverseTailChecks.load();r["reverse_history_only"]=reverseHistoryOnly.load();
        {std::lock_guard lock(admission);r["active_fibers"]=active.size();r["open_tiles"]=open.size();}
        {std::lock_guard lock(reasonMutex);for(const auto&[reason,count]:reasons)r["stop_"+reason]=count;}
        for(size_t i=0;i<4;++i){r["worker_tier_seconds"].push_back(pool.workSeconds[i].load());r["worker_tier_jobs"].push_back(pool.jobs[i].load());}
        vcr::zarr::atomicWrite(output/(complete?"summary.json":"progress.json"),r.dump(2)+'\n');std::cout<<r.dump()<<std::endl;return r;
    }
    Json run() {
        {std::lock_guard lock(admission);loadMore();}
        auto last=Clock::now();
        while(finishedTiles.load()<keys.size()&&!cancel.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));pool.rethrow();
            {std::lock_guard lock(admission);loadMore();}
            if(seconds(last)>=10){progress();last=Clock::now();}
        }
        pool.stop();pool.rethrow();return progress(!cancel.load());
    }
};
}
Json runFiberStreamVolume(const FiberPredictionSource& p,const vc::lasagna::NormalSampler& n,
    const FiberTraceConfig& t,const FiberChunkTraceConfig& c,const Json& options,
    const std::vector<std::array<int,3>>& keys,const std::filesystem::path& output,std::atomic_bool& cancel) {
    Stream stream(p,n,fiberStreamTraceConfig(t,options.value("reverse_consistency",true)),c,options,keys,output,cancel);
    return stream.run();
}
} // namespace vc::fiber_tracer
