#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <future>
#include <stdexcept>
#include <vector>

namespace vc::objects {
// Coarse independent native tasks, shared by bulk readers and preparation.
// A callback owns its task's data; connections, when used, remain task-confined.
template<class F>void parallelFor(size_t count,size_t workers,const F& work)
{
    if(!workers)throw std::invalid_argument("parallel worker count must be positive");
    if(!count)return;
    if(workers==1||count==1){for(size_t i=0;i<count;++i)work(i);return;}
    std::atomic<size_t> next{0};std::atomic<bool> failed{false};std::vector<std::future<void>> jobs;
    for(size_t i=0;i<std::min(count,workers);++i)jobs.push_back(std::async(std::launch::async,[&]{
        try{for(size_t n;!failed.load()&&(n=next.fetch_add(1))<count;)work(n);}catch(...){failed.store(true);throw;}
    }));
    std::exception_ptr error;for(auto& job:jobs)try{job.get();}catch(...){if(!error)error=std::current_exception();}
    if(error)std::rethrow_exception(error);
}

// The rows of `parts` (moved out, the parts left empty) as one vector sorted by `less`, in parallel: splitters from
// a sample, every part scattered into disjoint bucket ranges, the buckets sorted on their own. With distinct keys
// the result is the one std::sort gives.
template<class T,class Less>std::vector<T> parallelSortedConcat(std::vector<std::vector<T>*> parts,const Less& less,size_t workers)
{
    size_t total=0;for(const auto* p:parts)total+=p->size();
    std::vector<T> out;if(!total)return out;
    const size_t buckets=std::max<size_t>(1,std::min<size_t>(workers*16,total/4096+1));
    std::vector<T> sample;const size_t per=std::max<size_t>(1,total/(buckets*32));
    for(const auto* p:parts)for(size_t i=0;i<p->size();i+=per)sample.push_back((*p)[i]);
    std::sort(sample.begin(),sample.end(),less);
    std::vector<T> splitters;
    for(size_t b=1;b<buckets;++b)splitters.push_back(sample[b*sample.size()/buckets]);
    const auto bucketOf=[&](const T& row){return size_t(std::upper_bound(splitters.begin(),splitters.end(),row,less)-splitters.begin());};
    std::vector<std::vector<size_t>> counts(parts.size(),std::vector<size_t>(buckets,0));
    std::vector<std::vector<uint32_t>> where(parts.size());
    parallelFor(parts.size(),workers,[&](size_t n){auto& rows=*parts[n];where[n].resize(rows.size());
        for(size_t i=0;i<rows.size();++i){const auto b=bucketOf(rows[i]);where[n][i]=uint32_t(b);++counts[n][b];}});
    // Bucket-major offsets: bucket b holds part 0's rows of b, then part 1's, ...
    std::vector<size_t> bucketStart(buckets+1,0);std::vector<std::vector<size_t>> at(parts.size(),std::vector<size_t>(buckets));
    size_t offset=0;
    for(size_t b=0;b<buckets;++b){bucketStart[b]=offset;for(size_t n=0;n<parts.size();++n){at[n][b]=offset;offset+=counts[n][b];}}
    bucketStart[buckets]=offset;
    out.resize(total);
    parallelFor(parts.size(),workers,[&](size_t n){auto& rows=*parts[n];auto& next=at[n];
        for(size_t i=0;i<rows.size();++i)out[next[where[n][i]]++]=std::move(rows[i]);
        std::vector<T>().swap(rows);std::vector<uint32_t>().swap(where[n]);});
    parallelFor(buckets,workers,[&](size_t b){std::sort(out.begin()+bucketStart[b],out.begin()+bucketStart[b+1],less);});
    return out;
}
// Exact order statistics of the floats value(i), i < count, where keep(i) (NaN skipped): per q the value of rank
// floor(q (n - 1)), NaN without any. Two parallel passes: a histogram of the top 16 bits of an order-preserving key,
// then a selection inside the bins holding the ranks.
template<class Value,class Keep>std::vector<double> parallelQuantiles(size_t count,const Value& value,const Keep& keep,const std::vector<double>& qs,size_t workers)
{
    constexpr size_t bins=1u<<16;
    const auto key=[](float v){uint32_t b;std::memcpy(&b,&v,4);return (b&0x80000000u)?~b:(b|0x80000000u);};
    const size_t parts=std::max<size_t>(1,std::min(workers,count));
    const auto range=[&](size_t p){return std::pair<size_t,size_t>{count*p/parts,count*(p+1)/parts};};
    std::vector<std::vector<uint64_t>> hist(parts,std::vector<uint64_t>(bins,0));
    parallelFor(parts,workers,[&](size_t p){auto [a,b]=range(p);for(size_t i=a;i<b;++i){if(!keep(i))continue;const float v=value(i);if(std::isnan(v))continue;++hist[p][key(v)>>16];}});
    std::vector<uint64_t> total(bins,0);
    for(const auto& h:hist)for(size_t k=0;k<bins;++k)total[k]+=h[k];
    uint64_t n=0;for(const auto t:total)n+=t;
    std::vector<double> out(qs.size(),std::nan(""));
    if(!n)return out;
    // Per q: its bin and its rank inside the bin.
    std::vector<std::pair<size_t,uint64_t>> at(qs.size());
    for(size_t j=0;j<qs.size();++j){
        uint64_t r=uint64_t(std::clamp(qs[j],0.,1.)*double(n-1)),before=0;size_t k=0;
        while(before+total[k]<=r){before+=total[k];++k;}
        at[j]={k,r-before};
    }
    std::vector<size_t> wanted;for(const auto& [k,r]:at)wanted.push_back(k);
    std::sort(wanted.begin(),wanted.end());wanted.erase(std::unique(wanted.begin(),wanted.end()),wanted.end());
    std::vector<std::vector<std::vector<float>>> got(parts,std::vector<std::vector<float>>(wanted.size()));
    parallelFor(parts,workers,[&](size_t p){auto [a,b]=range(p);for(size_t i=a;i<b;++i){if(!keep(i))continue;const float v=value(i);if(std::isnan(v))continue;
        const auto w=std::lower_bound(wanted.begin(),wanted.end(),size_t(key(v)>>16));if(w!=wanted.end()&&*w==size_t(key(v)>>16))got[p][size_t(w-wanted.begin())].push_back(v);}});
    for(size_t j=0;j<qs.size();++j){
        const size_t w=size_t(std::lower_bound(wanted.begin(),wanted.end(),at[j].first)-wanted.begin());
        std::vector<float> v;for(auto& g:got)v.insert(v.end(),g[w].begin(),g[w].end());
        std::nth_element(v.begin(),v.begin()+std::ptrdiff_t(at[j].second),v.end());
        out[j]=double(v[size_t(at[j].second)]);
    }
    return out;
}
}
