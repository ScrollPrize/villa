"""The training export of fold fits: fold_label_export.py <fit dir> <slices dir> <export dir> <commit> <slice name>...

<fit dir>: the vc_fold_planes outputs (curve / limbs models) and the fold_slice_render previews <name>_model* of each
slice; <slices dir>: the vc_fold_slices outputs with the painted <name>.tif.
Per slice <export>/slices/<name>/: fold_planes.tsv (vc_fold_planes' table), fold_planes3.tsv (the three-plane model,
fold_model_geometry.planes3_rows, arc = RC = 250), fold_planes.obj, fit.log, fold_planes_preview.jpg (vc_fold_planes'
panels), model_preview.jpg (derived curve / limbs), model_planes3_preview.jpg (the three-plane model drawn from its
parameters), model_layers.tif (the fold_slice_render layers), slice.json, annotation.tif, slice_ct.jpg, and
slice_planes/ = vc_fold_planes' slice OBJs. Root: the combined fold_planes.tsv, fold_planes3.tsv (leading column
slice; read by fold_probe.load_planes) and fold_planes.obj (groups <slice>/traceN).
"""
import os
import shutil
import sys

import numpy as np

from dinovol_2.folds import fold_model_geometry as foldmodel

if len(sys.argv) < 6:
    raise SystemExit(__doc__.split('\n\n')[0])
L,SL,E,commit,names=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],sys.argv[5:];ARC=250.
cols3=['trace','row','col','x','y','z','ev_x','ev_y','ev_z','observed','peak','close_x','close_y','close_z',
       'na_x','na_y','na_z','pa_x','pa_y','pa_z','nb_x','nb_y','nb_z','pb_x','pb_y','pb_z']
allt,all3,objs=[],[],[]
for n in names:
    d=f'{E}/slices/{n}';os.makedirs(d+'/slice_planes',exist_ok=True)
    P=np.genfromtxt(f'{L}/{n}_planes.tsv',names=True);M=foldmodel.planes3_rows(P,ARC)
    shutil.copy(f'{L}/{n}_planes.tsv',d+'/fold_planes.tsv');shutil.copy(f'{L}/{n}_planes.obj',d+'/fold_planes.obj')
    shutil.copy(f'{L}/run_{n}.log',d+'/fit.log');shutil.copy(f'{L}/{n}_planes.jpg',d+'/fold_planes_preview.jpg')
    shutil.copy(f'{L}/{n}_model.jpg',d+'/model_preview.jpg');shutil.copy(f'{L}/{n}_model_planes3.jpg',d+'/model_planes3_preview.jpg')
    shutil.copy(f'{L}/{n}_model.tif',d+'/model_layers.tif')
    shutil.copy(f'{SL}/{n}.json',d+'/slice.json');shutil.copy(f'{SL}/{n}.tif',d+'/annotation.tif');shutil.copy(f'{SL}/{n}.jpg',d+'/slice_ct.jpg')
    for f in os.listdir(L):
        if f.startswith(n+'_slice_'):shutil.copy(f'{L}/{f}',d+'/slice_planes/'+f.replace(n+'_',''))
    rows=[]
    for i in range(len(P)):
        v=[int(P['trace'][i]),int(P['row'][i]),int(P['col'][i]),P['x'][i],P['y'][i],P['z'][i],P['ev_x'][i],P['ev_y'][i],P['ev_z'][i],int(M['observed'][i]),M['peak'][i],
           *M['close'][i],*M['na'][i],*M['pa'][i],*M['nb'][i],*M['pb'][i]]
        rows.append('\t'.join(str(z) if isinstance(z,int) else ('nan' if np.isnan(z) else '%.6g'%z) for z in v))
    open(d+'/fold_planes3.tsv','w').write('\t'.join(cols3)+'\n'+'\n'.join(rows)+'\n')
    all3+=[n+'\t'+r for r in rows]
    lines=open(f'{L}/{n}_planes.tsv').read().splitlines();hdr=lines[0];allt+=[n+'\t'+r for r in lines[1:]]
    objs.append((n,open(f'{L}/{n}_planes.obj').read().splitlines()))
open(E+'/fold_planes.tsv','w').write('slice\t'+hdr+'\n'+'\n'.join(allt)+'\n')
open(E+'/fold_planes3.tsv','w').write('slice\t'+'\t'.join(cols3)+'\n'+'\n'.join(all3)+'\n')
with open(E+'/fold_planes.obj','w') as o:
    o.write(f'# fold planes of {len(names)} slices (code {commit}): one group <slice>/traceN per fold, vertex order = rows of fold_planes.tsv\n');base=0
    for n,ls in objs:
        nv=0
        for l in ls:
            if l.startswith('g '):o.write(f'g {n}/{l[2:]}\n')
            elif l.startswith('v '):o.write(l+'\n');nv+=1
            elif l.startswith('f '):o.write('f '+' '.join(str(int(t)+base) for t in l.split()[1:])+'\n')
        base+=nv
print(f'{len(allt)} vertices of {len(names)} slices exported to {E}')
