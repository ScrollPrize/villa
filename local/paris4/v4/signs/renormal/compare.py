"""compare.py <store a> <store b> [box]: per crossing of the region graph (fibres with strip samples in the box,
matched by edge UUID) the angle between the two stores' normal axes (sign-free), and the share with a valid normal
on both sides. Experiment check only."""
import sys,json,numpy as np
from vc_object_store import CollectionReader
from vesuvius.neural_tracing.fiber_trace_3d.fiber_graph_store import FiberGraph
box=json.loads(sys.argv[3]) if len(sys.argv)>3 else [0,0,18500,40000,40000,19500]
with CollectionReader(sys.argv[1]) as s:fibers=s.strip_fibers_in_box(box)
A=FiberGraph(sys.argv[1],fibers=fibers);B=FiberGraph(sys.argv[2],fibers=fibers)
ka=A.edge_uuid_bytes.view('V16').ravel();kb=B.edge_uuid_bytes.view('V16').ravel()
common,ia,ib=np.intersect1d(ka,kb,return_indices=True)
print(f'crossings: {len(ka)} vs {len(kb)}, common {len(common)}')
for side in 'ab':
    na=getattr(A,'normal_'+side)[ia];nb=getattr(B,'normal_'+side)[ib]
    va=getattr(A,'valid_'+side)[ia];vb=getattr(B,'valid_'+side)[ib];both=va&vb
    ang=np.degrees(np.arccos(np.clip(np.abs(np.sum(na[both]*nb[both],1)),0,1)))
    print(f'side {side}: valid both {100*both.mean():.2f} %, only a {100*(va&~vb).mean():.2f} %, only b {100*(vb&~va).mean():.2f} %; '
          f'axis angle (deg) p50 {np.median(ang):.2f} p90 {np.percentile(ang,90):.2f} p99 {np.percentile(ang,99):.2f} max {ang.max():.2f}')
