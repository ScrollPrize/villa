"""arcs.py <solve config.json (resolved, from <store>.work)> <outliers npz> <out npz> [links prefix]: the winding solve's own constraint arcs
(fiber_wgraph_geometry._assemble_arcs, same settings) scored against the stored windings of that solve. Per fibre: equation
and sign arcs, their weight, weighted |residual|, arcs off by >= 1 turn, sign violations. Every arc touching a fibre of the
outliers npz is kept whole. Scaffold arcs are left out.
With a links prefix also writes VCWLNK1 link files for vc_fiber_sign winding_cut_input (fibre = index into ids):
<prefix>-all (every arc at its weight), -met (equation and sign arcs the solve meets exactly), -met-eq (met equation arcs).
With a dump path after it also saves every equation and sign arc (a, b, target, weight, side, residual) as npz."""
import sys,json,time,numpy as np
from vesuvius.neural_tracing.fiber_trace_3d import fiber_wgraph_geometry as G, fiber_packed_priors as P
from vesuvius.neural_tracing.fiber_trace_3d.fiber_wgraph_stages import _fiber_columns,_selected_run
cfg=json.load(open(sys.argv[1]));out=sys.argv[3];t0=time.monotonic()
native={}
real=P._geometry
class Spy:
    def __init__(s,x):s.x=x
    def __getattr__(s,n):
        f=getattr(s.x,n)
        if n!='prepare_winding_graph':return f
        def wrap(*a,**k):
            r=f(*a,**k);native.update({key:np.asarray(v) for key,v in r.items() if hasattr(v,'__len__') and not isinstance(v,(str,dict))});return r
        return wrap
P._geometry=lambda paths:Spy(real(paths))
settings=G.winding_settings(cfg)
from vc_object_store import CollectionReader
with CollectionReader(cfg['database']) as s:src=s.source
sel=G._input_lineage(cfg,settings=settings)
graph,paths,ids,family,nsign,_=G._read_winding_inputs(cfg,src,sel,stage='winding',modes=settings)
print('inputs read',round(time.monotonic()-t0),'s',flush=True)
g,counts,(root,offset)=G._assemble_arcs(cfg,settings,graph,paths,ids,family,nsign,sign_run=sel['normal_sign'])
print('arcs',round(time.monotonic()-t0),'s; native keys',{k:v.shape for k,v in native.items()},json.dumps(counts)[:1500],flush=True)
assert root is None
c=_fiber_columns(cfg['result_store'],_selected_run(cfg['result_store'],'winding',None))
cid=np.asarray(c['ids']);at=np.clip(np.searchsorted(cid,ids),0,len(cid)-1);ok=(cid[at]==ids)&np.asarray(c['selected_winding_valid'],bool)[at]
w=np.where(ok,np.asarray(c['selected_winding'],np.int64)[at],0);n=len(ids)

def score(a,b,t,wt,side):
    f=(a<n)&(b<n)&ok[np.minimum(a,n-1)]&ok[np.minimum(b,n-1)]
    r=np.full(len(a),np.nan);r[f]=G.arc_residual(w[b[f]]-w[a[f]],t[f],side[f]);return r
eq=dict(a=native['a'],b=native['b'],t=native['target'],wt=native['weight'],side=np.zeros(len(native['a']),np.int64))
sg=dict(a=native['sign_a'],b=native['sign_b'],t=native['sign_target'],wt=native['sign_weight'],side=native['sign_side'])
O=np.load(sys.argv[2]);want=np.zeros(n,bool);want[np.searchsorted(ids,O['ids'])]=True;assert (ids[np.searchsorted(ids,O['ids'])]==O['ids']).all()
res=dict(ids=ids,winding=w,solved=ok,family=np.asarray(family),normal_sign=np.asarray(nsign))
for name,A in (('eq',eq),('sign',sg)):
    r=score(A['a'],A['b'],A['t'],A['wt'],A['side']);fin=np.isfinite(r);a,b=A['a'],A['b']
    ends=np.concatenate([a[fin],b[fin]]);rr=np.concatenate([r[fin]]*2);ww=np.concatenate([A['wt'][fin]]*2)
    res[name+'_arcs']=np.bincount(ends,minlength=n);res[name+'_weight']=np.bincount(ends,ww,minlength=n)
    res[name+'_wres']=np.bincount(ends,ww*rr,minlength=n);res[name+'_bad']=np.bincount(ends,rr>=1,minlength=n)
    res[name+'_bad_weight']=np.bincount(ends,ww*(rr>=1),minlength=n)
    k=want[np.minimum(a,n-1)]&(a<n)|want[np.minimum(b,n-1)]&(b<n)
    for key in ('a','b','t','wt','side'):res[f'{name}_touch_{key}']=A[key][k]
    res[f'{name}_touch_res']=r[k]
    # cost change of moving one fibre by +1 / -1 winding (everything else fixed), summed over its arcs
    for d,lab in ((1,'plus'),(-1,'minus')):
        tb=np.where(fin,A['wt']*(G.arc_residual(w[b]-w[a]+d,A['t'],A['side'])-np.nan_to_num(r)),0.)   # b moves
        ta=np.where(fin,A['wt']*(G.arc_residual(w[b]-w[a]-d,A['t'],A['side'])-np.nan_to_num(r)),0.)   # a moves
        res[f'{name}_shift_{lab}']=np.bincount(b,tb,minlength=n)+np.bincount(a,ta,minlength=n)
    print(name,'arcs',len(a),'scored',fin.sum(),'residual>=1: %.3f %%'%(100*(r[fin]>=1).mean()),flush=True)
if len(sys.argv)>4:
    def links(path,parts):
        a=np.concatenate([p[0] for p in parts]);b=np.concatenate([p[1] for p in parts]);wt=np.concatenate([p[2] for p in parts]).astype(np.float64)
        with open(path,'wb') as f:
            f.write(b'VCWLNK1\0');f.write(np.array([n,len(a)],np.uint64).tobytes())
            f.write(a.astype(np.int64).tobytes());f.write(b.astype(np.int64).tobytes());f.write(wt.tobytes())
        print('links',path,len(a),flush=True)
    sc={name:score(A['a'],A['b'],A['t'],A['wt'],A['side']) for name,A in (('eq',eq),('sign',sg))}
    sel=lambda A,m:(A['a'][m],A['b'][m],A['wt'][m])
    ins=lambda A:(A['a']<n)&(A['b']<n)
    links(sys.argv[4]+'-all',[sel(eq,ins(eq)),sel(sg,ins(sg))])
    links(sys.argv[4]+'-met',[sel(eq,sc['eq']==0),sel(sg,sc['sign']==0)])
    links(sys.argv[4]+'-met-eq',[sel(eq,sc['eq']==0)])
if len(sys.argv)>5:
    np.savez(sys.argv[5],**{f'{name}_{key}':A[key] for name,A in (('eq',eq),('sign',sg)) for key in ('a','b','t','wt','side')},
             **{f'{name}_r':sc[name] for name in ('eq','sign')})
np.savez(out,**res);print('done',round(time.monotonic()-t0),'s',flush=True)
