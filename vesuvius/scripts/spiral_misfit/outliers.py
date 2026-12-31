"""Per-fibre spiral misfit of a fit_spiral run: positions of the fibres whose mean winding offset exceeds a threshold.
usage: outliers.py <run dir> <fibre store> <out npz> [threshold turns]"""
import sys,uuid,numpy as np
from vesuvius.neural_tracing.tracers.shared.annotations.fiber_store import read_polyline_arrays
run,store,out=sys.argv[1:4];th=float(sys.argv[4]) if len(sys.argv)>4 else .5
d=np.load(run+'/fiber_satisfied_fitted.npz')
ids=np.array([str(uuid.UUID(bytes=bytes(b))) for b in d['fiber_uuid']])
m=d['largest']&(np.abs(d['mean_offset'])>th)
order=np.argsort(ids[m]);want=ids[m][order]
got,geo=read_polyline_arrays(store,want,workers=32,trusted_immutable='auto');assert np.array_equal(got,want)
xyz=np.asarray(geo.values).reshape(-1,3);off=np.asarray(geo.offsets).astype(np.int64)
np.savez(out,ids=want,offset=d['mean_offset'][m][order],frac=d['satisfied_fraction'][m][order],n=d['point_count'][m][order],xyz=xyz,offsets=off)
