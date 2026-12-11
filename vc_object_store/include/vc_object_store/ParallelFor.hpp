#pragma once
#include <algorithm>
#include <atomic>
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
}
