"""Draw fibres, a winding map and fitted fold models on a fold labelling slice (vc_fold_slices).

Out: <prefix>.tif (all pages RGB(A), so GIMP opens each as a layer; a grey or YCbCr page hides the others or shifts
colours): ``ct`` true RGB JPEG (quality 80), then the pages below; and <prefix>.jpg (the CT with everything drawn on it).

--fibres: an OBJ of polylines (one ``o`` per fibre, ``v x y z`` in level-0 voxels), projected along the slice normal onto
the slice: segments with both ends within +-slab voxels of the plane. Page ``fibres`` (red on transparent).
--spiral: a winding map directory (field.f32 + field.json: the winding coordinate on a regular grid), sampled trilinearly
at every slice pixel; page ``spiral`` = its lines at every <every>-th integer value, each line coloured by its value
(tab10 without its red, 9-colour cycle), 2 px.
--planes: a vc_fold_planes table (<slice>_planes.tsv, with the model columns): per <row-step>-th col-0 vertex (the
vertices on the slice), with <arc> = the curve window RC of vc_fold_planes: page ``fit`` = the derived model
(fold_model_geometry.derived: curve yellow, limbs cyan), page ``planes3`` = the three-plane model drawn from its
parameters (fold_model_geometry.planes3, closed form, magenta; parameters and the mean point distance to the derived
curve in <prefix>_planes3.tsv, the drawing alone in <prefix>_planes3.jpg). Vertex as a dot.
"""
import argparse
import json

import cv2
import numpy as np
import tifffile

from dinovol_2.folds import fold_model_geometry as foldmodel

p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
p.add_argument('slice_json', help='<name>.json of vc_fold_slices')
p.add_argument('slice_ct', help='the slice CT image (<name>.jpg)')
p.add_argument('out', help='output prefix')
p.add_argument('--fibres', help='OBJ of fibre polylines')
p.add_argument('--slab', type=float, default=512., help='fibre half slab, voxels')
p.add_argument('--spiral', help='winding map directory')
p.add_argument('--every', type=int, default=1, help='winding lines at every n-th integer value')
p.add_argument('--planes', help='vc_fold_planes table')
p.add_argument('--row-step', type=int, default=4)
p.add_argument('--arc', type=float, default=250., help='curve window RC of vc_fold_planes, voxels')
args = p.parse_args()
S=json.load(open(args.slice_json));ct=cv2.imread(args.slice_ct,cv2.IMREAD_GRAYSCALE);out=args.out
slab=args.slab;spiral=args.spiral;every=args.every;planes=args.planes;rstep=args.row_step;arc=args.arc
o=np.array(S['origin']);u=np.array(S['u']);v=np.array(S['v']);n=np.array(S['normal']);px=S['voxels_per_px']
mask=np.zeros_like(ct);pieces=[]
for line in open(args.fibres) if args.fibres else ():
    if line.startswith('o '):pieces.append([])
    elif line.startswith('v ') and pieces:pieces[-1].append([float(t) for t in line.split()[1:4]])
hit=0
for p in pieces:
    p=np.array(p)-o;d=p@n;c=np.stack([p@u,p@v],1)/px;ok=np.abs(d)<=slab;seg=ok[1:]&ok[:-1]
    hit+=seg.any()
    for a,b in zip(c[:-1][seg],c[1:][seg]):cv2.line(mask,tuple(np.round(a).astype(int)),tuple(np.round(b).astype(int)),255,2)
if args.fibres:print(f'fibres with a segment within +-{slab:.0f} voxels of the slice: {hit} of {len(pieces)} ({100*hit/max(1,len(pieces)):.1f} %), '
      f'mask covers {100*np.mean(mask>0):.2f} % of the slice')
lines=None
if spiral:
    from scipy.ndimage import map_coordinates
    F=json.load(open(spiral+'/field.json'));nx,ny,nz=F['size_xyz'];cell=F['cell'];fo=np.array(F['origin'])
    fld=np.memmap(spiral+'/field.f32',np.float32,'r',shape=(nz,ny,nx))
    r,c=np.mgrid[0:ct.shape[0],0:ct.shape[1]].astype(np.float32)
    g=[(o[a]+px*(c*u[a]+r*v[a])-fo[a])/cell for a in range(3)]  # grid coords x y z
    lo=[max(0,int(np.floor(x.min()))-1) for x in g];hi=[int(np.ceil(x.max()))+2 for x in g]
    sub=np.asarray(fld[lo[2]:hi[2],lo[1]:hi[1],lo[0]:hi[0]],np.float32)
    val=map_coordinates(sub,[g[2]-lo[2],g[1]-lo[1],g[0]-lo[0]],order=1,cval=np.nan)
    val[ct==0]=np.nan;k=np.floor(val/every)
    on=np.zeros(ct.shape,bool);lk=np.zeros(ct.shape,np.int64)
    d=(k[1:,:]!=k[:-1,:])&np.isfinite(val[1:,:])&np.isfinite(val[:-1,:]);on[1:,:]|=d;lk[1:,:][d]=np.maximum(k[1:,:],k[:-1,:])[d]
    d=(k[:,1:]!=k[:,:-1])&np.isfinite(val[:,1:])&np.isfinite(val[:,:-1]);on[:,1:]|=d;lk[:,1:][d]=np.maximum(k[:,1:],k[:,:-1])[d]
    on=cv2.dilate(on.astype(np.uint8),np.ones((2,2),np.uint8))>0;lk=cv2.dilate(lk.astype(np.float32),np.ones((2,2),np.uint8)).astype(np.int64)
    tab=np.array([[31,119,180],[255,127,14],[44,160,44],[148,103,189],[140,86,75],[227,119,194],[127,127,127],[188,189,34],[23,190,207]],np.uint8)
    lines=np.zeros(ct.shape+(4,),np.uint8);lines[on,:3]=tab[lk[on]%len(tab)];lines[on,3]=255
    print(f'spiral {spiral}: value on the slice p1 / p99 {np.nanpercentile(val,1):.1f} / {np.nanpercentile(val,99):.1f}, lines every {every}')
fit=None;fit3=None
if planes:
    P=np.genfromtxt(planes,names=True);P=P[(P['col']==0)&(P['row']%rstep==0)]
    fit=np.zeros(ct.shape+(4,),np.uint8);fit3=np.zeros(ct.shape+(4,),np.uint8);Y=(255,230,0,255);C=(0,230,255,255);M=(255,0,255,255)
    pj=lambda A:np.round(np.stack([(A-o)@u,(A-o)@v],-1)/px).astype(np.int32).reshape(-1,1,2)
    rows=[]
    for q in P:
        col=C if q['model']==1 else Y;X=foldmodel.frame(q)[0]
        for L in foldmodel.derived(q,arc):cv2.polylines(fit,[pj(L)],False,col,2)
        cv2.circle(fit,tuple(pj(X)[0,0]),3,col,-1)
        m=foldmodel.planes3(q,arc)
        for L in m['lines']:cv2.polylines(fit3,[pj(L)],False,M,2)
        cv2.circle(fit3,tuple(pj(X)[0,0]),3,M,-1)
        rows.append((int(q['trace']),int(q['row']),m['a_a'],m['a_b'],m['peak'],m['observed'],m['resid']))
    R=np.array(rows)
    with open(out+'_planes3.tsv','w') as f:
        f.write('trace\trow\tlimb_a_deg\tlimb_b_deg\tpeak\tobserved\tresid\n')
        for r in rows:f.write('%d\t%d\t%.2f\t%.2f\t%.1f\t%d\t%.2f\n'%r)
    print(f'fit: {len(P)} col-0 vertices (every {rstep}th row): curve {100*np.mean(P["model"]==0):.0f} %, limbs {100*np.mean(P["model"]==1):.0f} %; '
          f'three-plane model vs derived curve, mean point distance (voxels) p50/p90/max: curve {np.percentile(R[R[:,5]==1,6],[50,90,100]).round(1)}, limbs {np.percentile(R[R[:,5]==0,6],[50,90,100]).round(1) if (R[:,5]==0).any() else "-"}')
red=np.zeros(ct.shape+(4,),np.uint8);red[mask>0]=(255,0,0,255)
pages=[('ct',np.repeat(ct[...,None],3,2),'jpeg')]+[(nm,im,'lzw') for nm,im in (('fibres',red if args.fibres else None),('spiral',lines),('fit',fit),('planes3',fit3)) if im is not None]
with tifffile.TiffWriter(out+'.tif') as tw:  # all pages RGB(A), GIMP-style page tags: GIMP opens every page as a layer
    for k,(nm,im,cp) in enumerate(pages):
        tw.write(im,photometric='rgb',compression=cp,compressionargs={'level':80,'outcolorspace':'RGB'} if cp=='jpeg' else None,extrasamples=[2] if im.shape[2]==4 else None,subfiletype=2,metadata=None,
                 extratags=[(285,'s',0,nm,True),(297,'H',2,(k,len(pages)),True)])
rgb=cv2.cvtColor(ct,cv2.COLOR_GRAY2BGR)
if lines is not None:a=lines[...,3]>0;rgb[a]=lines[a][:,2::-1]
rgb[mask>0]=(0,0,255)
if fit is not None:a=fit[...,3]>0;rgb[a]=fit[a][:,2::-1]
if fit3 is not None:  # second jpg: the three-plane model instead of the derived curves
    rgb3=cv2.cvtColor(ct,cv2.COLOR_GRAY2BGR);rgb3[mask>0]=(0,0,255);a=fit3[...,3]>0;rgb3[a]=fit3[a][:,2::-1];cv2.imwrite(out+'_planes3.jpg',rgb3,[cv2.IMWRITE_JPEG_QUALITY,90])
cv2.imwrite(out+'.jpg',rgb,[cv2.IMWRITE_JPEG_QUALITY,90])
