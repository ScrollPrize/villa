// Build components under hard one-observation-per-ray conflicts.
// No neighboring component can annex a second peak on an existing ray.
#include <algorithm>
#include <cmath>
#include <vector>
#include <unordered_set>

namespace {
struct Edge {
    int i,j;
    float cost;
    bool operator<(const Edge& o) const {
        return cost<o.cost || (cost==o.cost && (i<o.i || (i==o.i&&j<o.j)));
    }
};
struct ComponentForest {
    std::vector<int> par,head,nxt;
    std::vector<std::unordered_set<int>> seen;
    const int* ray;
    static constexpr int SMALL=12;
    ComponentForest(int N,const int* r):par(N,-1),head(N),nxt(N,-1),seen(N),ray(r){for(int i=0;i<N;i++)head[i]=i;}
    int root(int i){return par[i]<0?i:par[i]=root(par[i]);}
    bool join(int x,int y){
        x=root(x);y=root(y);
        if(x==y)return false;
        if(par[x]>par[y])std::swap(x,y);
        int last=-1;
        for(int t=head[y];t>=0;t=nxt[t]){
            if(par[x]>-SMALL){
                for(int u=head[x];u>=0;u=nxt[u])if(ray[t]==ray[u])return false;
            }else if(seen[x].count(ray[t]))return false;
            last=t;
        }
        if(par[x]+par[y]<=-SMALL){
            if(par[x]>-SMALL)for(int t=head[x];t>=0;t=nxt[t])seen[x].insert(ray[t]);
            for(int t=head[y];t>=0;t=nxt[t])seen[x].insert(ray[t]);
        }
        nxt[last]=head[x];head[x]=head[y];
        par[x]+=par[y];par[y]=x;
        if(!seen[y].empty()){std::unordered_set<int>().swap(seen[y]);}
        return true;
    }
};
int assemble(int R,int C,int N,const int* ptr,const int* rl,
    const float* h,const float* p,const float* gx,const float* gy,const double* o,int* ids) {
    const double inc=o[0],maxs=o[1],sw=o[2],pw=o[3],gw=o[4],dia=o[5],gap=o[6],gcost=o[7],bar=o[8];
    ComponentForest groups(N,rl);
    for(int u=1;u<=gap;u++){
        if(u>1&&u!=2&&u!=4&&u!=8&&u!=12)continue;
        std::vector<Edge> edges;
        edges.reserve(N*(dia?5:3));
        for(int i=0;i<N;i++){
            int r=rl[i],x=r%C,y=r/C;
            for(int b=0;b<=1;b++)for(int a=-1;a<=1;a++) {
                if((b==0&&a<1)||(!dia&&a&&b))continue;
                int dx=a*u,dy=b*u;
                if((x+dx)<0||x+dx>=C||y+dy>=R)continue;
                int z=r+dx+dy*C;
                double dd=std::sqrt(dx*dx+dy*dy),w=dd*inc;
                double allowed=maxs*w+1.;
                auto match=[&](int j){
                    double del=h[j]-h[i];
                    if(std::abs(del)>allowed)return;
                    double g1=dx*gx[i]+dy*gy[i],g2=dx*gx[j]+dy*gy[j];
                    double s=std::abs(del)/w,shape=std::abs(g1-g2)/w;
                    double pred=std::abs(del-.5*(g1+g2))/w;
                    double trust=1.-std::min(p[i],p[j]);
                    double value=sw*s+pred+pw*trust+gw*shape+.04*(std::abs(dx)&&dy)+gcost*(u-1);
                    if(value<=bar)edges.push_back({i,j,float(value)});
                };
                for(int j=ptr[z];j<ptr[z+1];j++){
                    if(h[j]>h[i]+allowed)break;
                    match(j);
                }
            }
        }
        std::sort(edges.begin(),edges.end());
        for(auto& e:edges)groups.join(e.i,e.j);
    }
    int n=0;
    for(int i=0;i<N;i++){ids[i]=groups.root(i);if(ids[i]==i)n++;}
    return n;
}
}

#if defined(_WIN32)
#define SCOPE __declspec(dllexport)
#else
#define SCOPE __attribute__((visibility("default")))
#endif

// Fixed origin, depth-sorted peaks on a bounded regular grid.
extern "C" SCOPE int sp_components(int rows, int cols, int n,
    const int* offsets, const int* rays, const float* depth, const float* score,
    const float* dx, const float* dy, const double* settings, int* output) {
    if (!offsets || !rays || !depth || !score || !dx || !dy || !settings || !output ||
        rows < 1 || cols < 1 || rows > 1024 || cols > 1024 ||
        n < 1 || n > 500000 || offsets[0] != 0 || offsets[rows*cols] != n)
        return -1;
    for (int r=0;r<rows*cols;r++) {
        int a=offsets[r], b=offsets[r+1];
        if (a<0 || b<a || b>n || b-a>256) return -1;
        for (int j=a;j<b;j++) {
            if (rays[j]!=r || (j>a && depth[j]<=depth[j-1]) ||
                !std::isfinite(depth[j]) || !std::isfinite(score[j]) ||
                !std::isfinite(dx[j]) || !std::isfinite(dy[j])) return -2;
        }
    }
    for (int i=0;i<9;i++) if (!std::isfinite(settings[i])) return -3;
    if (settings[0]<=0 || settings[6]<1 || settings[6]>12 || settings[1]<0) return -3;
    try {
        return assemble(rows,cols,n,offsets,rays,depth,score,dx,dy,settings,output);
    } catch (...) { return -4; }
}

