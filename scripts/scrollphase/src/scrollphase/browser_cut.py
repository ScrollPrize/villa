"""Independent, two-stage minimum-cut solver for the local volume inspector."""

SOLVER = r"""
// Every variable has one threshold event for each permitted increase.
// This implementation is independent of the native circulation solver.
function previewCut(g, actions) {
  const {lo, hi, rank, weight, links} = g;
  const n = rank.length;
  const base = new Int32Array(n+1);
  for (let i=0; i<n; ++i) base[i+1] = base[i]+hi[i]-lo[i];
  const source = base[n], sink = source+1, size = sink+1;
  if (source>400000) throw Error("This graph exceeds the offline preview limit.");
  function id(i,h) {
    if (h<=lo[i]) return source;
    if (h>hi[i]) return sink;
    return base[i]+h-lo[i]-1;
  }
  // Paired residual arcs with iterative blocking paths. No recursion or floating
  // cost perturbations are used. All capacities are exactly representable.
  function graph() {
    const head = new Int32Array(size).fill(-1), to=[], next=[], cap=[];
    function put(u,v,c) {
      next.push(head[u]); head[u]=to.length;
      to.push(v); cap.push(c);
    }
    function edge(u,v,a,b=0) {
      if (u===v || (!a && !b)) return;
      if (to.length>7000000) throw Error("Too many preview links.");
      put(u,v,a); put(v,u,b);
    }
    function solve(stop) {
      const level=new Int32Array(size), q=new Int32Array(size), cur=new Int32Array(size);
      const path=new Int32Array(size), bottle=new Float64Array(size+1);
      let cost=0;
      while (true) {
        level.fill(-1);
        let first=0,end=1; level[source]=0;q[0]=source;
        while (first<end) {
          const u=q[first++];
          for (let e=head[u]; e>=0; e=next[e]) {
            const v=to[e];
            if (cap[e]>0 && level[v]<0) { level[v]=level[u]+1; q[end++]=v; }
          }
        }
        if (level[sink]<0) return {cost,level};
        cur.set(head);
        let d=0, u=source;
        bottle[0]=stop;
        while (true) {
          if (u===sink) {
            const flow=bottle[d]; cost+=flow;
            if (cost>=stop) throw Error("The equations conflict with each other or a rank limit.");
            for(let j=0;j<d;j++) {
              const e=path[j]; cap[e]-=flow; cap[e^1]+=flow;
            }
            d=0;u=source;
            continue;
          }
          let e=cur[u];
          while (e>=0 && (cap[e]===0 || level[to[e]]!==level[u]+1)) e=next[e];
          cur[u]=e;
          if(e===-1){
            level[u]=-1;
            if(!d)break;
            const prev=path[--d];u=to[prev^1];cur[u]=next[prev];
          } else {
            bottle[d+1]=Math.min(bottle[d],cap[e]);
            path[d++]=e;u=to[e];
          }
        }
      }
    }
    return {edge,solve,cap,to};
  }
  // |x_i + m - x_j| is the count of unequal threshold events.
  let limit=1;
  for (const [i,j,w,m] of links)
    limit += w*Math.max(Math.abs(lo[i]+m-hi[j]),Math.abs(hi[i]+m-lo[j]));
  if (!Number.isSafeInteger(4*limit)) throw Error("Capacity bound exceeded.");
  const main=graph();
  for(let i=0;i<n;i++)for(let h=lo[i]+2;h<=hi[i];h++)
    main.edge(id(i,h),id(i,h-1),limit);
  for (const [i,j,w,m] of links) {
    const end=Math.max(hi[i]+m,hi[j]);
    for(let h=Math.min(lo[i]+m,lo[j])+1;h<=end;h++)
      main.edge(id(i,h-m),id(j,h),w,w);
  }
  for(const [a,b,d] of actions) {
    if(!Number.isSafeInteger(d)||!Number.isInteger(a)||a<0||a>=n||
       (b!==null&&(!Number.isInteger(b)||b<0||b>=n)))throw Error("Invalid review point or offset.");
    if(b===null) {
      if(d<lo[a]||d>hi[a]) throw Error("This pin is outside the rank range.");
      main.edge(source,id(a,d),limit);
      main.edge(id(a,d+1),sink,limit);
    } else {
      if((a===b && d!==0)||lo[a]>hi[b]+d||hi[a]<lo[b]+d)
        throw Error("The requested difference is outside the rank range.");
      const end=Math.max(hi[b]+d,hi[a]);
      for(let h=Math.min(lo[b]+d,lo[a])+1;h<=end;h++)
        main.edge(id(b,h-d),id(a,h),limit,limit);
    }
  }
  const value = main.solve(limit).cost;
  // All primary minimum cuts are precisely the closed sets of positive
  // residual arcs that contain the source and exclude the sink.
  const tie=graph();
  const big=1+weight.reduce((a,b)=>a+b,0);
  if(!Number.isSafeInteger(4*big))throw Error("Voxel bound exceeded.");
  for(let e=0;e<main.to.length;e+=2)
    tie.edge(main.to[e^1],main.to[e],main.cap[e]>0?big:0,main.cap[e^1]>0?big:0);
  for(let i=0;i<n;i++){
    tie.edge(source,id(i,rank[i]),weight[i]);
    tie.edge(id(i,rank[i]+1),sink,weight[i]);
  }
  const out=tie.solve(big);
  const x=lo.slice();
  let moved=0, nodes=0, energy=0;
  for(let i=0;i<n;i++){
    let off=false;
    for(let j=base[i];j<base[i+1];j++){
      if(out.level[j]===-1)off=true;
      else if(off)throw Error("Threshold closure failed.");
      else x[i]++;
    }
    if(x[i]!==rank[i]){moved+=weight[i];nodes++;}
  }
  for(const [i,j,w,m]of links)energy+=w*Math.abs(x[j]-x[i]-m);
  for(const [a,b,d]of actions)
    if(x[a]-(b===null?0:x[b])!==d)throw Error("An equation failed.");
  if(energy!==value||moved!==out.cost)throw Error("Cross-check of the two objectives failed.");
  return {rank:x,moved,nodes,energy};
}
"""
