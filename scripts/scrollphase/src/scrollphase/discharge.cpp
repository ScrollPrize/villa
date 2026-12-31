// Residual push-relabel with source and sink absorbed into signed terminal excess.
// Positive excess is unused source capacity. Negative values are sink demand.
// No third-party code. Standard C++17, integer capacities throughout.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

namespace {
using Cap = std::int64_t;
constexpr Cap Max = (Cap(1)<<60);
struct Arc { int to, next; Cap residual; };
struct Node {
    Cap x;
    int head=-1, edge=-1, next=-1, h=-1;
};
class Cut {
    int n,front=-1,rear=-1;
    std::vector<Node> v;
    std::vector<Arc> a;
    std::vector<int> queue;
    std::int64_t scans=0;
    void active(int u) {
        const int h=v[u].h;
        if(h>=n)return;
        v[u].next=-1;
        if(rear<0)front=u;else v[rear].next=u;
        rear=u;
    }
    void global() {
        front=rear=-1;
        int pos=0,end=0;
        for(int i=0;i<n;i++){
            auto& t=v[i];
            t.h=(t.x<0?0:n);
            t.edge=t.head;
            if(!t.h)queue[end++]=i;
        }
        while(pos<end) {
            const int i=queue[pos++];
            for(int z=v[i].head;z>=0;z=a[z].next){
                int j=a[z].to;
                if(a[z^1].residual>0&&v[j].h==n){
                    v[j].h=v[i].h+1;
                    queue[end++]=j;
                    if(v[j].x>0)active(j);
                }
            }
        }
        scans=0;
    }
    void discharge(int i) {
        auto& u=v[i];
        while(u.x>0){
            if(u.edge<0){
                int best=n,edge=-1;
                for(int z=u.head;z>=0;z=a[z].next){
                    scans++;
                    if(a[z].residual>0&&v[a[z].to].h<best){
                        best=v[a[z].to].h;edge=z;
                    }
                }
                if(best>=n-1){u.h=n;return;}
                // If an edge opened behind the cursor, search from the best arc.
                u.h=best+1;u.edge=edge;
                continue;
            }
            scans++;
            Arc& e=a[u.edge];
            auto& t=v[e.to];
            if(e.residual>0 && u.h==1+t.h){
                const Cap d=std::min(u.x,e.residual);
                if(t.x<=0&&t.x+d>0)active(e.to);
                t.x+=d;u.x-=d;
                a[u.edge^1].residual+=d;
                e.residual-=d;
            }
            if(u.x>0)u.edge=e.next;
        }
    }
public:
    Cut(int count,int m):n(count),v(count),queue(count) {
        a.reserve(static_cast<size_t>(m)*2);
    }
    void terminal(int u,Cap d){v[u].x=-d;}
    void link(int u,int w,Cap f,Cap b){
        v[u].edge=static_cast<int>(a.size());
        a.push_back({w,v[u].head,f});
        v[u].head=v[u].edge;
        v[w].edge=static_cast<int>(a.size());
        a.push_back({u,v[w].head,b});
        v[w].head=v[w].edge;
    }
    bool residual(std::uint8_t* links) const {
        // For this network both the empty and the full assignment must be
        // optimal. Hence all source and terminal capacity has been matched.
        for (const auto &t:v)if (t.x!=0)return false;
        for (size_t i=0;i<a.size();i+=2){
            links[i/2]=static_cast<std::uint8_t>((a[i].residual>0?1:0)
                                               |(a[i+1].residual>0?2:0));
        }
        return true;
    }
    bool solve(std::uint8_t* mask,Cap* objective,bool largest){
        global();
        const std::int64_t period=2*static_cast<std::int64_t>(a.size())+n;
        while(front>=0){
            int i=front;
            front=v[i].next;
            if(front==-1)rear=-1;
            discharge(i);
            if(scans>period)global();
        }
        // Minimal source side of a minimum cut. Any remaining positive excess
        // can reach only a zero-surplus set, never an unsatisfied negative node.
        int pos=0,end=0;
        Cap remaining=0;
        for(int i=0;i<n;i++){
            mask[i]=v[i].x>0;
            if(mask[i]){remaining+=v[i].x;queue[end++]=i;}
        }
        while(pos<end){
            const int i=queue[pos++];
            for(int e=v[i].head;e>=0;e=a[e].next){
                if(a[e].residual==0)continue;
                const int j=a[e].to;
                if(v[j].x<0)return false;
                if(!mask[j]){mask[j]=1;queue[end++]=j;}
            }
        }
        if(largest){
            // All vertices not reaching an unsatisfied demand give the greatest
            // source side among minimum cuts. A reverse search suffices.
            global();
            for(int i=0;i<n;i++){
                if(mask[i]&&v[i].h<n)return false;
                mask[i]=v[i].h==n;
            }
        }
        *objective=-remaining;
        return true;
    }
};
}
#if defined(_WIN32)
#define SCOPE __declspec(dllexport)
#else
#define SCOPE __attribute__((visibility("default")))
#endif
extern "C" SCOPE int sp_minimum(int n,int m,const std::int64_t* delta,
 const std::int32_t* src,const std::int32_t* dst,const std::int64_t* forward,
 const std::int64_t* back,std::uint8_t* mask,std::int64_t* change,int largest,std::uint8_t* residual){
    if(n<1||m<0||m>1000000000||!delta||!mask||!change)return 1;
    if(m&&(!src||!dst||!forward||!back))return 1;
    try{
        Cut network(n,m);
        Cap available=0;
        for(int i=0;i<n;i++){
            if(delta[i]<-Max||delta[i]>Max)return 2;
            if(delta[i]<0){
                if(available>Max+delta[i])return 2;
                available-=delta[i];
            }
            network.terminal(i,delta[i]);
        }
        for(int i=0;i<m;i++){
            int u=src[i],v=dst[i];
            if(u<0||u>=n||v<0||v>=n||u==v)return 3;
            if(forward[i]<0||back[i]<0||forward[i]>Max||back[i]>Max)return 2;
            if(residual||forward[i]||back[i])network.link(u,v,forward[i],back[i]);
        }
        if(!network.solve(mask,change,largest!=0))return 4;
        if(residual&&!network.residual(residual))return 7;
        return 0;
    }catch(const std::bad_alloc&){return 5;}catch(...){return 6;}
}

#ifdef SCROLLPHASE_PYEXT
// Python loads this module only to locate the platform specific shared library.
// The numerical interface uses ctypes, releases the GIL and needs no NumPy ABI.
#include <Python.h>
static PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, "_discharge", "Native integer cut kernel", -1, nullptr,
    nullptr, nullptr, nullptr, nullptr
};
PyMODINIT_FUNC PyInit__discharge() { return PyModule_Create(&definition); }
#endif


