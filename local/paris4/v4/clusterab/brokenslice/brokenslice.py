"""brokenslice.py <slice json> <slice ct jpg> <out prefix> [slab] [spiral dir] [every] [planes tsv] [row step] [arc]: the A/B 'high' group (gen2 free solve winding >= 58,
../objexport/groups.txt), H-tagged fibres only (family 0 of the classification run in v3/pass2/signs.vcobj), as their
strip polylines (../objexport/fibres_high.obj, cut to the A/B box), projected along the slice normal onto the slice:
segments with both ends within +-slab voxels (default 512) of the plane. Out: <prefix>.tif (all pages RGB(A) so GIMP opens each as a layer (a grey or YCbCr page hides the others / shifts colours): ct true RGB JPEG (quality 80; tifffile's default stores YCbCr, which GIMP shows in odd colours), broken_h
RGBA LZW, red fibres on transparent) and <prefix>.jpg (CT with the fibres in red).
spiral dir (optional): a winding map run of fiber-surface-recon (field.f32 + field.json: spiral coordinate on a 64-voxel
grid), sampled trilinearly at every slice pixel; page spiral = its lines at every <every>-th integer value (default 1),
RGBA (transparent off the lines), each line coloured by its value (tab10 without its red, 9-colour cycle), 2 px; also in the jpg under
the fibres.
planes tsv (optional, ../../folds/planes/<slice>_planes.tsv, with the foldplanes model columns): per <row step>-th
(default 4) col-0 vertex (the vertices on the slice), with <arc> = the curve window RC of foldplanes (250): page fit = the
derived model (foldmodel.derived: curve yellow, limbs cyan), page planes3 = the three-plane model drawn from its
parameters (foldmodel.planes3, closed form, magenta; parameters and the mean point distance to the derived curve in
<out>_planes3.tsv, the drawing alone in <out>_planes3.jpg). Vertex as a dot."""
import sys,json,numpy as np,cv2,tifffile
from vesuvius.neural_tracing.fiber_trace_3d.fiber_wgraph_stages import _selected_run,_fiber_columns
D='/home/hendrik/villa_super/features/wgraph-lemon/local/paris4'
S=json.load(open(sys.argv[1]));ct=cv2.imread(sys.argv[2],cv2.IMREAD_GRAYSCALE);out=sys.argv[3]
slab=float(sys.argv[4]) if len(sys.argv)>4 else 512.
spiral=sys.argv[5] if len(sys.argv)>5 and sys.argv[5]!='-' else None;every=int(sys.argv[6]) if len(sys.argv)>6 else 1
planes=sys.argv[7] if len(sys.argv)>7 else None;rstep=int(sys.argv[8]) if len(sys.argv)>8 else 4;arc=float(sys.argv[9]) if len(sys.argv)>9 else 400.
groups={l.split()[0]:l.split()[2] for l in open(f'{D}/v4/clusterab/objexport/groups.txt')}
high=np.array(sorted(u for u,g in groups.items() if g=='high'))
st=f'{D}/v3/pass2/signs.vcobj'
fam=_fiber_columns(st,_selected_run(st,'classification',None),high,required=('family',))['family']
hset={u[:8] for u,f in zip(high,fam) if f==0}
print(f'high group: {len(high)} fibres, H-tagged {100*len(hset)/len(high):.1f} %')
o=np.array(S['origin']);u=np.array(S['u']);v=np.array(S['v']);n=np.array(S['normal']);px=S['voxels_per_px']
mask=np.zeros_like(ct);pieces=[];cur=None
for line in open(f'{D}/v4/clusterab/objexport/fibres_high.obj'):
    if line.startswith('o '):cur=[] if line[2:10] in hset else None;pieces.append(cur) if cur is not None else None
    elif line.startswith('v ') and cur is not None:cur.append([float(t) for t in line.split()[1:4]])
hit=0
for p in pieces:
    p=np.array(p)-o;d=p@n;c=np.stack([p@u,p@v],1)/px;ok=np.abs(d)<=slab;seg=ok[1:]&ok[:-1]
    hit+=seg.any()
    for a,b in zip(c[:-1][seg],c[1:][seg]):cv2.line(mask,tuple(np.round(a).astype(int)),tuple(np.round(b).astype(int)),255,2)
print(f'H pieces with a segment within +-{slab:.0f} voxels of the slice: {hit} of {len(pieces)} ({100*hit/max(1,len(pieces)):.1f} %), '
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
    import foldmodel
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
pages=[('ct',np.repeat(ct[...,None],3,2),'jpeg'),('broken_h',red,'lzw')]+[(nm,im,'lzw') for nm,im in (('spiral',lines),('fit',fit),('planes3',fit3)) if im is not None]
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
