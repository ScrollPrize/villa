"""Write the calibrated spiral-misfit score as an extension overlay on the spiral's fibre store.

python write_store.py <fibre store> <misfit_p.npz> <misfit_model.json> <offsets.npz> <out.vcobj>
"""
import json, sys, uuid
import numpy as np
from vc_object_store import CollectionReader, write_extension_store

fibres, scores, model, offsets, out = sys.argv[1:6]
d = np.load(scores)
ids, p = d['ids'], d['p'].astype(float)
if not np.isfinite(p).all() or len(np.unique(ids)) != len(ids):
    raise ValueError('scores must be finite and one per fibre')
keys = np.array([uuid.UUID(s).bytes for s in ids], dtype='S16')

# Coverage of the fibres the spiral fit actually used.
o = np.load(offsets)
spiral = np.unique(np.ascontiguousarray(o['fiber_uuid']).view('S16').ravel())
covered = np.isin(spiral, keys).mean()
print(f'spiral fibres with a score: {100*covered:.3f} %', flush=True)

meta = json.load(open(model))
with CollectionReader(fibres) as reader:
    source = reader.source
base_rate = float(p.mean())
table = dict(
    name='ext_fiber_spiral_misfit', extension='fiber-spiral-misfit', format_version=1,
    key_space='objects', versioned=False, based_on=[source], primary_key=['fiber_uuid'],
    columns=[dict(name='fiber_uuid', type='blob', nullable=False),
             dict(name='p', type='real', nullable=False)],
    provisioning=dict(target=meta['target'], winding_run_uuid='061f3b4d-7524-4730-a746-a95aa95cff19',
                      spiral_run='x_gen2_z18k_60k_anneal_pin', model='logistic, 18 solve features',
                      base_rate=round(base_rate, 8)))
rows = [[uuid.UUID(s).bytes, float(v)] for s, v in zip(ids, p)]
write_extension_store(out, [fibres], [table], {table['name']: rows})
print(f'wrote {out}: fibres scored {len(rows)}, base rate p {base_rate:.3e}', flush=True)
